"""Corpus provenance manifest, file hashing, PDF page counting, and verification."""

import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from proviso.errors import ConfigError, DataIntegrityError, NotFoundError, ParseError
from proviso.observability import get_logger
from proviso.store.models import DocKind

log = get_logger(__name__)

_SHA256_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
_URL_RE: re.Pattern[str] = re.compile(r"^https?://\S+$", re.IGNORECASE)
_UIN_RE: re.Pattern[str] = re.compile(r"[A-Z]{3}HLIP\d{5}V\d{6}")
_SPACE_RE: re.Pattern[str] = re.compile(r"\s+")
_UIN_SCAN_PAGES = 3
_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer


class CorpusDocument(BaseModel):
    """Provenance record for a single policy PDF tracked in ``manifest.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uin: str = Field(min_length=1)
    version: str = Field(min_length=1)
    insurer: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    doc_kind: DocKind
    file_name: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    sha256: str
    page_count: int = Field(ge=1)
    irdai_standard_product: bool = False
    notes: str | None = None

    @field_validator("uin", "version", "insurer", "product_name", mode="before")
    @classmethod
    def _strip_non_empty(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                msg = "Value must not be blank."
                raise ValueError(msg)
            return stripped
        return value

    @field_validator("file_name")
    @classmethod
    def _validate_file_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or "/" in stripped or "\\" in stripped or stripped in {".", ".."}:
            msg = (
                f"file_name {value!r} must be a plain filename inside raw_dir "
                "without directory separators."
            )
            raise ValueError(msg)
        return stripped

    @field_validator("source_url")
    @classmethod
    def _validate_source_url(cls, value: str) -> str:
        stripped = value.strip()
        if not _URL_RE.match(stripped):
            msg = f"source_url {value!r} must start with 'http://' or 'https://'."
            raise ValueError(msg)
        return stripped

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SHA256_RE.match(normalized):
            msg = f"sha256 {value!r} must be exactly 64 hexadecimal characters."
            raise ValueError(msg)
        return normalized


class CorpusManifest(BaseModel):
    """Committed YAML registry mapping policy UINs and doc kinds to raw PDFs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: tuple[CorpusDocument, ...] = ()

    @model_validator(mode="after")
    def _validate_unique_uin_doc_kind(self) -> Self:
        seen: set[tuple[str, DocKind]] = set()
        duplicates: list[str] = []
        for doc in self.documents:
            pair = (doc.uin, doc.doc_kind)
            if pair in seen:
                duplicates.append(f"({doc.uin}, {doc.doc_kind.value})")
            seen.add(pair)
        if duplicates:
            joined = ", ".join(sorted(set(duplicates)))
            msg = f"Duplicate (uin, doc_kind) entries in corpus manifest: {joined}."
            raise ValueError(msg)
        return self

    def find(self, uin: str, doc_kind: DocKind = DocKind.WORDING) -> CorpusDocument:
        """Return the manifest entry for ``(uin, doc_kind)`` or raise ``NotFoundError``."""
        for doc in self.documents:
            if doc.uin == uin and doc.doc_kind == doc_kind:
                return doc
        raise NotFoundError(
            f"No corpus manifest entry found for uin={uin!r}, doc_kind={doc_kind.value!r}.",
            details={"uin": uin, "doc_kind": doc_kind.value},
        )


def _format_manifest_validation_error(path: Path, exc: ValidationError) -> str:
    lines = [f"Invalid corpus manifest in {path}:"]
    for error in exc.errors():
        loc = ".".join(str(part) for part in error["loc"])
        prefix = f"  - {loc}: " if loc else "  - "
        msg = error["msg"].removeprefix("Value error, ")
        lines.append(f"{prefix}{msg}")
    return "\n".join(lines)


def _dump_yaml(payload: dict[str, Any]) -> str:
    """Serialize *payload* to human-readable YAML with a single typed cast."""
    safe_dump_fn = cast(
        Callable[..., str],
        yaml.safe_dump,  # pyright: ignore[reportUnknownMemberType]
    )
    return safe_dump_fn(payload, sort_keys=False, allow_unicode=True)


def load_manifest(path: Path) -> CorpusManifest:
    """Load and validate a YAML corpus manifest, raising ``ConfigError`` on failure."""
    if not path.is_file():
        raise ConfigError(f"Corpus manifest not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read corpus manifest {path}: {exc}") from exc

    try:
        raw_data: object = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML in corpus manifest {path}: {exc}") from exc

    if raw_data is None:
        raise ConfigError(f"Corpus manifest is empty: {path}")

    try:
        return CorpusManifest.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigError(_format_manifest_validation_error(path, exc)) from exc


def save_manifest(manifest: CorpusManifest, path: Path) -> None:
    """Atomically write *manifest* to *path* as human-readable YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump(mode="json")
    rendered = _dump_yaml(payload)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
        os.replace(tmp_path, path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise ConfigError(f"Failed to write corpus manifest {path}: {exc}") from exc


def sha256_file(path: Path, *, chunk_size: int = _HASH_CHUNK_BYTES) -> str:
    """Compute the lowercase 64-char SHA-256 hex digest of *path* in chunks."""
    if not path.is_file():
        raise ConfigError(f"PDF file not found: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def count_pdf_pages(path: Path) -> int:
    """Return the page count of PDF *path* using ``pypdfium2`` without loading torch."""
    if not path.is_file():
        raise ConfigError(f"PDF file not found: {path}")

    # pypdfium2 does not ship PEP 561 py.typed stubs; keep the narrow ignore isolated here.
    import pypdfium2 as pdfium  # pyright: ignore[reportMissingTypeStubs]

    pdf: Any = None
    try:
        pdf = pdfium.PdfDocument(path)
        page_count = len(pdf)
    except Exception as exc:
        raise ParseError(
            f"Failed to open PDF {path} with pypdfium2: {exc}",
            details={"path": str(path)},
        ) from exc
    finally:
        if pdf is not None:
            pdf.close()

    if page_count < 1:
        raise ParseError(
            f"PDF {path} contains 0 pages.",
            details={"path": str(path), "page_count": page_count},
        )
    return page_count


def extract_pdf_uins(path: Path, *, max_pages: int = _UIN_SCAN_PAGES) -> tuple[str, ...]:
    """Extract unique IRDAI health UINs found in the first *max_pages* pages of *path*.

    Whitespace is stripped before matching ``[A-Z]{3}HLIP\\d{5}V\\d{6}`` so PDF
    glyph spacing or line breaks inside a UIN do not hide version mismatches.
    """
    if not path.is_file():
        raise ConfigError(f"PDF file not found: {path}")

    # pypdfium2 does not ship PEP 561 py.typed stubs; keep the narrow ignore isolated here.
    import pypdfium2 as pdfium  # pyright: ignore[reportMissingTypeStubs]

    found: list[str] = []
    seen: set[str] = set()
    pdf: Any = None
    try:
        pdf = pdfium.PdfDocument(path)
        pages_to_scan = min(len(pdf), max_pages)
        for page_index in range(pages_to_scan):
            page: Any = pdf[page_index]
            textpage: Any = None
            try:
                textpage = page.get_textpage()
                compact = _SPACE_RE.sub("", str(textpage.get_text_bounded()))
                for match in _UIN_RE.findall(compact):
                    if match not in seen:
                        seen.add(match)
                        found.append(match)
            finally:
                if textpage is not None:
                    textpage.close()
                page.close()
    except Exception as exc:
        raise ParseError(
            f"Failed to scan UINs in PDF {path} with pypdfium2: {exc}",
            details={"path": str(path)},
        ) from exc
    finally:
        if pdf is not None:
            pdf.close()

    return tuple(found)


CorpusAddStatus = Literal["added", "unchanged", "replaced"]


@dataclass(frozen=True)
class CorpusAddResult:
    """Outcome of registering a PDF in the corpus manifest."""

    document: CorpusDocument
    status: CorpusAddStatus
    copied_to: Path | None


def add_corpus_document(
    pdf_path: Path,
    *,
    manifest_path: Path,
    raw_dir: Path,
    uin: str,
    version: str,
    insurer: str,
    product_name: str,
    doc_kind: DocKind,
    source_url: str,
    irdai_standard_product: bool = False,
    notes: str | None = None,
    replace: bool = False,
    allow_uin_mismatch: bool = False,
) -> CorpusAddResult:
    """Hash, verify UIN, copy (if needed), and idempotently register a PDF in ``manifest.yaml``.

    - Scans the first 3 pages for ``[A-Z]{3}HLIP\\d{5}V\\d{6}``; if any UIN is
      found and none matches *uin*, raises ``ConfigError`` unless
      ``allow_uin_mismatch=True``. If no UIN is found, logs a warning and continues.
    - If ``(uin, doc_kind)`` already exists with the same SHA-256: no-op (``unchanged``).
    - If ``(uin, doc_kind)`` exists with a different SHA-256: raises
      ``DataIntegrityError`` unless ``replace=True``.
    """
    if not pdf_path.is_file():
        raise ConfigError(f"Source PDF does not exist: {pdf_path}")

    digest = sha256_file(pdf_path)
    page_count = count_pdf_pages(pdf_path)

    expected_uin = uin.strip()
    declared_uins = extract_pdf_uins(pdf_path)
    if not declared_uins:
        log.warning(
            "corpus.add.uin_not_found",
            file_name=pdf_path.name,
            expected_uin=expected_uin,
            pages_scanned=_UIN_SCAN_PAGES,
        )
    elif expected_uin not in declared_uins:
        declared_list = ", ".join(declared_uins)
        if not allow_uin_mismatch:
            raise ConfigError(
                f"PDF declares UIN(s) {declared_list}, not {expected_uin}; "
                "you may have an older or different version. "
                "Pass --allow-uin-mismatch to override intentionally.",
                details={
                    "file_name": pdf_path.name,
                    "expected_uin": expected_uin,
                    "declared_uins": list(declared_uins),
                },
            )
        log.warning(
            "corpus.add.uin_mismatch_allowed",
            file_name=pdf_path.name,
            expected_uin=expected_uin,
            declared_uins=list(declared_uins),
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    dest_path = raw_dir / pdf_path.name
    copied_to: Path | None = None
    if pdf_path.resolve() != dest_path.resolve():
        shutil.copy2(pdf_path, dest_path)
        copied_to = dest_path

    try:
        new_doc = CorpusDocument(
            uin=uin,
            version=version,
            insurer=insurer,
            product_name=product_name,
            doc_kind=doc_kind,
            file_name=pdf_path.name,
            source_url=source_url,
            sha256=digest,
            page_count=page_count,
            irdai_standard_product=irdai_standard_product,
            notes=notes,
        )
    except ValidationError as exc:
        raise ConfigError(_format_manifest_validation_error(manifest_path, exc)) from exc

    manifest = load_manifest(manifest_path) if manifest_path.is_file() else CorpusManifest()

    existing_index: int | None = None
    for idx, existing in enumerate(manifest.documents):
        if existing.uin == new_doc.uin and existing.doc_kind == new_doc.doc_kind:
            existing_index = idx
            break

    if existing_index is not None:
        existing_doc = manifest.documents[existing_index]
        if existing_doc.sha256 == new_doc.sha256:
            return CorpusAddResult(document=existing_doc, status="unchanged", copied_to=copied_to)
        if not replace:
            raise DataIntegrityError(
                f"Manifest already contains ({new_doc.uin}, {new_doc.doc_kind.value}) "
                f"with a different SHA-256 ({existing_doc.sha256[:12]} vs {new_doc.sha256[:12]}). "
                "Pass --replace to overwrite intentionally.",
                details={
                    "uin": new_doc.uin,
                    "doc_kind": new_doc.doc_kind.value,
                    "existing_sha256": existing_doc.sha256,
                    "incoming_sha256": new_doc.sha256,
                },
            )
        updated_docs = tuple(
            new_doc if idx == existing_index else doc for idx, doc in enumerate(manifest.documents)
        )
        save_manifest(CorpusManifest(documents=updated_docs), manifest_path)
        return CorpusAddResult(document=new_doc, status="replaced", copied_to=copied_to)

    updated_docs = (*manifest.documents, new_doc)
    save_manifest(CorpusManifest(documents=updated_docs), manifest_path)
    return CorpusAddResult(document=new_doc, status="added", copied_to=copied_to)


VerifyItemStatus = Literal["ok", "missing", "sha256_mismatch", "page_count_mismatch", "parse_error"]


@dataclass(frozen=True)
class CorpusVerifyItem:
    """Verification status of a single manifest document."""

    document: CorpusDocument
    status: VerifyItemStatus
    actual_sha256: str | None = None
    actual_page_count: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class CorpusVerifyReport:
    """Aggregate result of ``verify_corpus``."""

    items: tuple[CorpusVerifyItem, ...]
    untracked_files: tuple[str, ...]

    @property
    def is_ok(self) -> bool:
        """Return True iff every manifest entry matches and no untracked PDFs exist."""
        return all(item.status == "ok" for item in self.items) and len(self.untracked_files) == 0


def verify_corpus(manifest_path: Path, raw_dir: Path) -> CorpusVerifyReport:
    """Verify every manifest file in *raw_dir* and flag untracked PDFs."""
    manifest = load_manifest(manifest_path)
    tracked_names = {doc.file_name for doc in manifest.documents}

    items: list[CorpusVerifyItem] = []
    for doc in manifest.documents:
        pdf_path = raw_dir / doc.file_name
        if not pdf_path.is_file():
            items.append(
                CorpusVerifyItem(
                    document=doc,
                    status="missing",
                    detail=f"File not found in {raw_dir}",
                )
            )
            continue

        actual_hash = sha256_file(pdf_path)
        if actual_hash != doc.sha256:
            items.append(
                CorpusVerifyItem(
                    document=doc,
                    status="sha256_mismatch",
                    actual_sha256=actual_hash,
                    detail=f"expected {doc.sha256[:12]}, got {actual_hash[:12]}",
                )
            )
            continue

        try:
            actual_pages = count_pdf_pages(pdf_path)
        except ParseError as exc:
            items.append(
                CorpusVerifyItem(
                    document=doc,
                    status="parse_error",
                    actual_sha256=actual_hash,
                    detail=exc.message,
                )
            )
            continue

        if actual_pages != doc.page_count:
            items.append(
                CorpusVerifyItem(
                    document=doc,
                    status="page_count_mismatch",
                    actual_sha256=actual_hash,
                    actual_page_count=actual_pages,
                    detail=f"expected {doc.page_count} pages, got {actual_pages}",
                )
            )
            continue

        items.append(
            CorpusVerifyItem(
                document=doc,
                status="ok",
                actual_sha256=actual_hash,
                actual_page_count=actual_pages,
                detail="verified",
            )
        )

    untracked: list[str] = []
    if raw_dir.is_dir():
        for entry in sorted(raw_dir.iterdir()):
            if (
                entry.is_file()
                and entry.suffix.lower() == ".pdf"
                and entry.name not in tracked_names
            ):
                untracked.append(entry.name)

    return CorpusVerifyReport(items=tuple(items), untracked_files=tuple(untracked))
