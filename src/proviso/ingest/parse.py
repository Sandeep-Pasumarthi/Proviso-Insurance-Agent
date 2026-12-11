"""Layout-aware PDF parsing via Docling with a two-layer content-addressed cache.

Layer 1 caches raw ``DoclingDocument`` JSON keyed on PDF bytes, Docling package
versions, model snapshot identity, and semantic pipeline options. Layer 2 caches
the post-processed ``ParsedDocument`` (canonical B* text, generic furniture
stripping, and ``QualityReport``) keyed on the Layer 1 JSON bytes,
``POSTPROC_VERSION``, and ``pypdfium2`` version — so post-processing edits never
re-run Docling.

Docling and PyTorch are imported lazily inside functions so importing
``proviso.ingest`` stays fast and unit tests never load torch.
"""

import hashlib
import importlib.metadata
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proviso.config.settings import IngestDevice, IngestSettings
from proviso.errors import ConfigError, ParseError
from proviso.ingest.blocks import ParsedDocument, from_docling
from proviso.ingest.corpus import sha256_file
from proviso.ingest.normalize import strip_page_furniture
from proviso.ingest.preflight import PagePreflight, PreflightReport, preflight_page_glyphs
from proviso.ingest.quality import StageTimings, compute_quality_report
from proviso.ingest.textlayer import Glyph, PageGlyphReader
from proviso.observability import get_logger

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

log = get_logger(__name__)

# Bump by hand whenever textlayer, preflight, furniture, or quality post-processing
# changes so Layer 2 invalidates cleanly without re-running Docling (Layer 1).
POSTPROC_VERSION: str = "1"

_DOCLING_VERSION_PACKAGES: tuple[str, ...] = (
    "docling",
    "docling-core",
    "docling-parse",
    "docling-ibm-models",
)
_VERSION_SAFE_RE: re.Pattern[str] = re.compile(r"[^0-9A-Za-z._-]+")


def _safe_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


def get_docling_version() -> str:
    """Return the installed ``docling`` package version string."""
    return _safe_pkg_version("docling")


def get_docling_versions() -> dict[str, str]:
    """Return installed versions of all four output-affecting Docling packages."""
    return {pkg: _safe_pkg_version(pkg) for pkg in _DOCLING_VERSION_PACKAGES}


def get_pypdfium2_version() -> str:
    """Return the installed ``pypdfium2`` package version string."""
    return _safe_pkg_version("pypdfium2")


def _hf_hub_dir() -> Path:
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _read_hf_repo_revision(hub_dir: Path, repo_prefix: str) -> str | None:
    """Return the HF snapshot commit hash for a cached repo prefix, if present."""
    if not hub_dir.is_dir():
        return None
    matches = sorted(
        entry
        for entry in hub_dir.iterdir()
        if entry.is_dir() and entry.name.startswith(repo_prefix)
    )
    for repo_dir in matches:
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                commit = ref_main.read_text(encoding="utf-8").strip()
            except OSError:
                commit = ""
            if commit:
                return f"{repo_dir.name}:{commit[:12]}"
        snapshots_dir = repo_dir / "snapshots"
        if snapshots_dir.is_dir():
            snaps = sorted(s.name for s in snapshots_dir.iterdir() if s.is_dir())
            if snaps:
                return f"{repo_dir.name}:{snaps[-1][:12]}"
    return None


def get_model_identity(settings: IngestSettings) -> dict[str, str]:
    """Resolve layout and TableFormer model identities for Layer 1 cache keying.

    Checks ``settings.artifacts_path`` when configured, otherwise inspects the
    local HuggingFace hub cache (``refs/main`` or ``snapshots/<commit>``) for
    ``docling-layout-heron`` and ``docling-models``. Falls back to the installed
    ``docling-ibm-models`` version when HF snapshot hashes are unavailable (for
    example before the first download or in unit tests).
    """
    ibm_models_ver = _safe_pkg_version("docling-ibm-models")

    if settings.artifacts_path is not None and settings.artifacts_path.is_dir():
        entries = sorted(p.name for p in settings.artifacts_path.iterdir() if p.is_dir())
        if entries:
            digest = hashlib.sha256("|".join(entries).encode("utf-8")).hexdigest()[:12]
            return {
                "source": "artifacts_path",
                "artifacts_hash": digest,
                "docling_ibm_models": ibm_models_ver,
            }

    hub_dir = _hf_hub_dir()
    layout_rev = _read_hf_repo_revision(hub_dir, "models--docling-project--docling-layout")
    table_rev = _read_hf_repo_revision(hub_dir, "models--docling-project--docling-models")

    return {
        "layout": layout_rev or f"docling-ibm-models:{ibm_models_ver}",
        "tableformer": table_rev or f"docling-ibm-models:{ibm_models_ver}",
    }


def pipeline_options_fingerprint(settings: IngestSettings) -> str:
    """Return a stable 12-char SHA-256 digest of output-affecting pipeline options.

    ``num_threads`` is excluded because it affects execution speed, not parsed
    output. Changing ``ocr`` or ``table_mode`` changes the digest and invalidates
    any stale Layer 1 cache entry automatically.
    """
    payload = {
        "do_table_structure": True,
        "do_cell_matching": True,
        "table_mode": settings.table_mode,
        "ocr": settings.ocr,
        "replace_broken_text_layer": settings.ocr == "auto",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def build_docling_cache_key(
    file_sha256: str,
    settings: IngestSettings,
    *,
    versions: Mapping[str, str] | None = None,
    model_identity: Mapping[str, str] | None = None,
) -> str:
    """Build the Layer 1 (Docling JSON) content-addressed cache identifier.

    Combines ``sha256(file)`` with the versions of ``docling``, ``docling-core``,
    ``docling-parse``, and ``docling-ibm-models``, the layout and TableFormer
    model identity, and ``pipeline_options_fingerprint(settings)``.
    """
    resolved_versions = dict(versions) if versions is not None else get_docling_versions()
    resolved_models = (
        dict(model_identity) if model_identity is not None else get_model_identity(settings)
    )
    manifest = {
        "versions": resolved_versions,
        "models": resolved_models,
        "options": pipeline_options_fingerprint(settings),
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    env_hash = hashlib.sha256(encoded).hexdigest()[:16]
    return f"{file_sha256}_{env_hash}"


def build_parsed_cache_key(
    layer1_json_sha256: str,
    *,
    postproc_version: str | None = None,
    pypdfium2_version: str | None = None,
) -> str:
    """Build the Layer 2 (``ParsedDocument`` JSON) content-addressed cache identifier.

    Combines ``sha256(layer-1 JSON bytes)`` with ``POSTPROC_VERSION`` (read at
    call time, never bound as a default argument) and the installed ``pypdfium2``
    version so post-processing changes invalidate Layer 2 without re-running Docling.
    """
    raw_pp = postproc_version if postproc_version is not None else POSTPROC_VERSION
    raw_ver = pypdfium2_version if pypdfium2_version is not None else get_pypdfium2_version()
    safe_ver = _VERSION_SAFE_RE.sub("_", raw_ver.strip()) or "unknown"
    safe_pp = _VERSION_SAFE_RE.sub("_", raw_pp.strip()) or "0"
    return f"{layer1_json_sha256}_pp{safe_pp}_{safe_ver}"


def _detect_runtime_device(requested: IngestDevice) -> str:  # pragma: no cover
    """Resolve the concrete torch accelerator device string (``cuda``/``mps``/``cpu``).

    Marked ``no cover`` because importing torch runs only under ``-m docling``.
    """
    if requested == IngestDevice.CPU:
        return "cpu"

    import torch

    cuda_available = bool(torch.cuda.is_available())
    if requested == IngestDevice.CUDA:
        if not cuda_available:
            raise ParseError(
                "PROVISO_INGEST__DEVICE=cuda was requested, but torch.cuda.is_available() "
                "is False. Verify your NVIDIA driver and PyTorch CUDA wheel, or set "
                "PROVISO_INGEST__DEVICE=cpu.",
                details={"requested_device": requested.value},
            )
        return "cuda"

    if cuda_available:
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and bool(mps_backend.is_available()):
        return "mps"
    return "cpu"


def build_converter(settings: IngestSettings) -> "DocumentConverter":  # pragma: no cover
    """Construct a configured Docling ``DocumentConverter`` for PDF ingestion.

    Marked ``no cover`` because instantiating Docling models runs under ``-m docling``.
    """
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        OcrAutoOptions,
        OcrMode,
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    device_map = {
        IngestDevice.AUTO: AcceleratorDevice.AUTO,
        IngestDevice.CPU: AcceleratorDevice.CPU,
        IngestDevice.CUDA: AcceleratorDevice.CUDA,
    }
    accelerator_options = AcceleratorOptions(
        num_threads=settings.num_threads,
        device=device_map[settings.device],
    )

    table_mode = (
        TableFormerMode.ACCURATE if settings.table_mode == "accurate" else TableFormerMode.FAST
    )
    table_options = TableStructureOptions(
        do_cell_matching=True,
        mode=table_mode,
    )

    pipeline_kwargs: dict[str, Any] = {
        "do_table_structure": True,
        "table_structure_options": table_options,
        "accelerator_options": accelerator_options,
    }
    if settings.artifacts_path is not None:
        pipeline_kwargs["artifacts_path"] = str(settings.artifacts_path)

    if settings.ocr == "off":
        pipeline_kwargs["do_ocr"] = False
    elif settings.ocr == "force":
        pipeline_kwargs["do_ocr"] = True
        pipeline_kwargs["ocr_options"] = OcrAutoOptions(mode=OcrMode.FULL_PAGE)
    else:
        # "auto": OcrMode.DEFAULT runs PDF_AWARE_LAYOUT_REGIONS (OCRing only
        # regions without native PDF text cells), and replace_broken_text_layer=True
        # replaces pages whose embedded PDF font/CMap layer is broken.
        pipeline_kwargs["do_ocr"] = True
        pipeline_kwargs["ocr_options"] = OcrAutoOptions(
            mode=OcrMode.DEFAULT,
            replace_broken_text_layer=True,
        )

    pipeline_options = PdfPipelineOptions(**pipeline_kwargs)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def _read_layer1_device(meta_path: Path) -> str:
    if not meta_path.is_file():
        return "cache"
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "cache"
    return str(raw.get("device", "cache"))


def _write_layer1_meta(meta_path: Path, *, device: str, versions: Mapping[str, str]) -> None:
    meta_path.write_text(
        json.dumps({"device": device, "versions": dict(versions)}, indent=2),
        encoding="utf-8",
    )


def _preflight_and_load_glyphs(
    path: Path,
    *,
    sha256: str,
) -> tuple[PreflightReport, dict[int, tuple[Glyph, ...]]]:
    pages: list[PagePreflight] = []
    textless_pages: list[int] = []
    garbled_pages: list[int] = []
    glyphs_by_page: dict[int, tuple[Glyph, ...]] = {}

    with PageGlyphReader(path, sha256=sha256) as reader:
        for page_idx in range(reader.page_count):
            page_no = page_idx + 1
            glyphs = reader.get_page(page_idx)
            glyphs_by_page[page_no] = glyphs
            stats = preflight_page_glyphs(page_no, glyphs)
            pages.append(stats)
            if stats.textless:
                textless_pages.append(page_no)
            if stats.garbled:
                garbled_pages.append(page_no)

    report = PreflightReport(
        pages=tuple(pages),
        textless_pages=tuple(textless_pages),
        garbled_pages=tuple(garbled_pages),
    )
    return report, glyphs_by_page


def parse_pdf(
    path: Path,
    *,
    settings: IngestSettings,
    use_cache: bool = True,
) -> ParsedDocument:
    """Run the full M1.2a parse pipeline with two-layer content-addressed caching.

    Stages:
    1. Layer 2 cache lookup (skips both Docling and post-processing on hit).
    2. Preflight + cached ``pypdfium2`` glyph extraction per page.
    3. Docling standard pipeline (Layer 1 cached JSON).
    4. Canonical PDF text assembly (``B*``) and IR construction (``from_docling``).
    5. Generic furniture stripping (``strip_page_furniture``).
    6. Label-free ``QualityReport`` computation and Layer 2 cache write.

    Raises ``ConfigError`` if *path* does not exist, and ``ParseError`` if
    Docling returns any status other than ``ConversionStatus.SUCCESS``.
    """
    if not path.is_file():
        raise ConfigError(f"PDF file not found: {path}")

    started_total = time.perf_counter()
    file_sha256 = sha256_file(path)
    versions = get_docling_versions()
    model_identity = get_model_identity(settings)
    docling_version = versions.get("docling", "unknown")

    layer1_dir = settings.cache_dir / "docling"
    layer2_dir = settings.cache_dir / "parsed"
    docling_cache_id = build_docling_cache_key(
        file_sha256,
        settings,
        versions=versions,
        model_identity=model_identity,
    )
    layer1_path = layer1_dir / f"{docling_cache_id}.json"
    layer1_meta_path = layer1_dir / f"{docling_cache_id}.meta.json"

    # Fast path: Layer 1 exists and matching Layer 2 ParsedDocument cache exists.
    if use_cache and layer1_path.is_file():
        layer1_json_sha = sha256_file(layer1_path)
        parsed_cache_id = build_parsed_cache_key(layer1_json_sha)
        layer2_path = layer2_dir / f"{parsed_cache_id}.json"
        if layer2_path.is_file():
            raw_cached = json.loads(layer2_path.read_text(encoding="utf-8"))
            cached_parsed = ParsedDocument.from_dict(raw_cached)
            elapsed_total = time.perf_counter() - started_total
            result_doc = replace(
                cached_parsed,
                cache_hit=True,
                docling_cache_hit=True,
                elapsed_s=elapsed_total,
            )
            log.info(
                "ingest.parse.completed",
                file_name=path.name,
                cache_hit=True,
                docling_cache_hit=True,
                docling_cache_id=docling_cache_id,
                parsed_cache_id=parsed_cache_id,
                device=result_doc.device,
                page_count=result_doc.page_count,
                textless_pages=list(result_doc.textless_pages),
                garbled_pages=list(result_doc.garbled_pages),
                elapsed_s=round(elapsed_total, 4),
            )
            return result_doc

    # Stage 1: Preflight + glyph extraction (cached per (sha256, page_index)).
    t_pre = time.perf_counter()
    preflight_report, page_glyphs_by_page = _preflight_and_load_glyphs(path, sha256=file_sha256)
    preflight_s = time.perf_counter() - t_pre

    # Stage 2: Docling conversion (Layer 1 cache hit or fresh run).
    t_docling = time.perf_counter()
    if use_cache and layer1_path.is_file():
        from docling_core.types.doc.document import DoclingDocument

        docling_doc: Any = DoclingDocument.load_from_json(layer1_path)
        runtime_device = _read_layer1_device(layer1_meta_path)
        docling_cache_hit = True
    else:
        runtime_device = _detect_runtime_device(settings.device)
        converter = build_converter(settings)
        try:
            conv_result: Any = converter.convert(path, raises_on_error=False)
        except Exception as exc:
            raise ParseError(
                f"Docling conversion raised {type(exc).__name__} on {path.name}: {exc}",
                details={"path": str(path), "device": runtime_device},
            ) from exc

        status_value = str(getattr(conv_result.status, "value", conv_result.status)).lower()
        if status_value != "success":
            raw_errors = getattr(conv_result, "errors", []) or []
            error_messages = [str(err) for err in raw_errors]
            raise ParseError(
                f"Docling conversion did not succeed for {path.name} (status={status_value!r}).",
                details={
                    "path": str(path),
                    "status": status_value,
                    "errors": error_messages,
                    "device": runtime_device,
                },
            )

        docling_doc = conv_result.document
        layer1_dir.mkdir(parents=True, exist_ok=True)
        docling_doc.save_as_json(layer1_path)
        _write_layer1_meta(layer1_meta_path, device=runtime_device, versions=versions)
        docling_cache_hit = False
    docling_s = time.perf_counter() - t_docling

    # Stage 3: Canonical PDF text assembly (B*) + IR build.
    t_text = time.perf_counter()
    raw_parsed = from_docling(
        docling_doc,
        sha256=file_sha256,
        page_glyphs_by_page=page_glyphs_by_page,
        textless_pages=preflight_report.textless_pages,
        garbled_pages=preflight_report.garbled_pages,
        device=runtime_device,
        docling_version=docling_version,
        cache_hit=False,
        docling_cache_hit=docling_cache_hit,
    )
    textlayer_s = time.perf_counter() - t_text

    # Stage 4: Generic furniture stripping.
    t_furn = time.perf_counter()
    cleaned_doc, furniture_report = strip_page_furniture(raw_parsed)
    furniture_s = time.perf_counter() - t_furn

    elapsed_total = time.perf_counter() - started_total
    timings = StageTimings(
        preflight_s=preflight_s,
        docling_s=docling_s,
        textlayer_s=textlayer_s,
        furniture_s=furniture_s,
        total_s=elapsed_total,
    )
    quality_report = compute_quality_report(
        cleaned_doc,
        page_glyphs_by_page=page_glyphs_by_page,
        preflight=preflight_report,
        furniture_report=furniture_report,
        timings=timings,
    )
    final_doc = replace(cleaned_doc, quality=quality_report, elapsed_s=elapsed_total)

    # Persist Layer 2 ParsedDocument cache.
    layer1_json_sha = sha256_file(layer1_path)
    parsed_cache_id = build_parsed_cache_key(layer1_json_sha)
    layer2_dir.mkdir(parents=True, exist_ok=True)
    layer2_path = layer2_dir / f"{parsed_cache_id}.json"
    layer2_path.write_text(final_doc.to_json(indent=2), encoding="utf-8")

    log.info(
        "ingest.parse.completed",
        file_name=path.name,
        cache_hit=False,
        docling_cache_hit=docling_cache_hit,
        docling_cache_id=docling_cache_id,
        parsed_cache_id=parsed_cache_id,
        device=final_doc.device,
        page_count=final_doc.page_count,
        textless_pages=list(final_doc.textless_pages),
        garbled_pages=list(final_doc.garbled_pages),
        non_furniture_coverage=quality_report.non_furniture_coverage,
        furniture_removed=quality_report.furniture_removed_total,
        furniture_leak_pct=round(quality_report.furniture_leak_pct, 2),
        elapsed_s=round(elapsed_total, 4),
    )
    return final_doc
