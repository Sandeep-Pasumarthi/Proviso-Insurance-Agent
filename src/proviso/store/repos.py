"""Pure async repositories for policies, source documents, clauses, and ingestion runs."""

import hashlib
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from proviso.errors import DataIntegrityError, NotFoundError
from proviso.store.models import (
    Clause,
    ClauseType,
    DocKind,
    IngestionRun,
    IngestionRunKind,
    IngestionRunStatus,
    PolicyProduct,
    SourceDocument,
    TypeSource,
)


def sha256_text(text: str) -> str:
    """Return the lowercase 64-char SHA-256 hex digest of UTF-8 *text*."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ClauseInput:
    """Data-transfer record for inserting an immutable ``Clause`` row."""

    clause_id: str
    policy_product_id: uuid.UUID
    source_document_id: uuid.UUID
    section_path: str
    number: str
    clause_type: ClauseType
    doc_kind: DocKind
    text: str
    page_start: int
    page_end: int
    parent_clause_id: str | None = None
    heading: str | None = None
    text_hash: str | None = None
    bbox: dict[str, Any] | None = None
    irdai_excl_code: str | None = None
    type_source: TypeSource = TypeSource.RULE
    type_confidence: float | None = None

    def resolved_text_hash(self) -> str:
        """Return the explicit ``text_hash`` or compute SHA-256 from ``text``."""
        return self.text_hash if self.text_hash is not None else sha256_text(self.text)

    def to_row(self) -> dict[str, Any]:
        """Convert this input into a column mapping for PostgreSQL INSERT."""
        return {
            "clause_id": self.clause_id,
            "policy_product_id": self.policy_product_id,
            "source_document_id": self.source_document_id,
            "parent_clause_id": self.parent_clause_id,
            "section_path": self.section_path,
            "number": self.number,
            "heading": self.heading,
            "clause_type": self.clause_type,
            "doc_kind": self.doc_kind,
            "text": self.text,
            "text_hash": self.resolved_text_hash(),
            "page_start": self.page_start,
            "page_end": self.page_end,
            "bbox": self.bbox,
            "irdai_excl_code": self.irdai_excl_code,
            "type_source": self.type_source,
            "type_confidence": self.type_confidence,
        }


@dataclass(frozen=True)
class UpsertReport:
    """Counts returned by ``ClauseRepo.upsert_many``."""

    inserted: int
    unchanged: int


@dataclass(frozen=True)
class ClauseTreeNode:
    """Immutable tree node wrapping a ``Clause`` and its ordered direct children."""

    clause: Clause
    children: tuple["ClauseTreeNode", ...] = ()


def build_clause_tree(clauses: Sequence[Clause]) -> list[ClauseTreeNode]:
    """Build a forest of ``ClauseTreeNode``s from a flat list of clauses in O(N).

    Any clause with ``parent_clause_id is None`` (or whose parent is absent from
    *clauses*) becomes a root node. A ``visited`` guard prevents infinite
    recursion if corrupt data ever contains a cycle.
    """
    by_id: dict[str, Clause] = {clause.clause_id: clause for clause in clauses}
    children_by_parent: dict[str | None, list[Clause]] = defaultdict(list)

    for clause in clauses:
        parent_id = clause.parent_clause_id
        if parent_id is not None and parent_id not in by_id:
            parent_id = None
        children_by_parent[parent_id].append(clause)

    visited: set[str] = set()

    def _build(clause: Clause) -> ClauseTreeNode:
        visited.add(clause.clause_id)
        child_nodes = tuple(
            _build(child)
            for child in children_by_parent.get(clause.clause_id, ())
            if child.clause_id not in visited
        )
        return ClauseTreeNode(clause=clause, children=child_nodes)

    return [_build(root) for root in children_by_parent.get(None, ())]


class PolicyRepo:
    """Async repository for ``policy_product`` and ``source_document`` rows."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_product(
        self,
        *,
        uin: str,
        version: str,
        insurer: str,
        product_name: str,
        effective_from: date | None = None,
        effective_to: date | None = None,
        irdai_standard_product: bool = False,
    ) -> uuid.UUID:
        """Insert a policy product or update its non-key metadata on ``(uin, version)``."""
        stmt = (
            pg_insert(PolicyProduct)
            .values(
                id=uuid.uuid4(),
                uin=uin,
                version=version,
                insurer=insurer,
                product_name=product_name,
                effective_from=effective_from,
                effective_to=effective_to,
                irdai_standard_product=irdai_standard_product,
            )
            .on_conflict_do_update(
                index_elements=[PolicyProduct.uin, PolicyProduct.version],
                set_={
                    "insurer": insurer,
                    "product_name": product_name,
                    "effective_from": effective_from,
                    "effective_to": effective_to,
                    "irdai_standard_product": irdai_standard_product,
                },
            )
            .returning(PolicyProduct.id)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one()

    async def get_product(self, product_id: uuid.UUID) -> PolicyProduct:
        """Return the ``PolicyProduct`` for *product_id* or raise ``NotFoundError``."""
        product = await self._session.get(PolicyProduct, product_id)
        if product is None:
            raise NotFoundError(
                f"Policy product not found: {product_id}",
                details={"policy_product_id": str(product_id)},
            )
        return product

    async def add_source_document(
        self,
        *,
        policy_product_id: uuid.UUID,
        doc_kind: DocKind,
        sha256: str,
        source_url: str,
        file_name: str,
        page_count: int,
        parsed_at: datetime | None = None,
    ) -> uuid.UUID:
        """Record a source PDF idempotently, keyed by ``sha256``."""
        stmt = (
            pg_insert(SourceDocument)
            .values(
                id=uuid.uuid4(),
                policy_product_id=policy_product_id,
                doc_kind=doc_kind,
                sha256=sha256,
                source_url=source_url,
                file_name=file_name,
                page_count=page_count,
                parsed_at=parsed_at,
            )
            .on_conflict_do_nothing(index_elements=[SourceDocument.sha256])
            .returning(SourceDocument.id)
        )
        try:
            inserted_id = (await self._session.execute(stmt)).scalar_one_or_none()
        except IntegrityError as exc:
            raise DataIntegrityError(
                f"Source document violates a database integrity constraint: {exc.orig}",
                details={"sha256": sha256},
            ) from exc

        if inserted_id is not None:
            return inserted_id

        existing_stmt = select(SourceDocument.id).where(SourceDocument.sha256 == sha256)
        return (await self._session.execute(existing_stmt)).scalar_one()


class ClauseRepo:
    """Async repository for immutable ``clause`` rows."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_many(
        self,
        clauses: Sequence[ClauseInput],
        *,
        batch_size: int = 500,
    ) -> UpsertReport:
        """Idempotently insert clauses in batches, rejecting hash mismatches.

        Callers should pass clauses in parent-before-child order so self-FK
        references resolve across batch boundaries. Re-ingesting identical
        content (same ``clause_id`` and ``text_hash``) is a no-op counted in
        ``unchanged``. Re-ingesting the same ``clause_id`` with a different
        ``text_hash`` raises ``DataIntegrityError``.
        """
        if batch_size < 1:
            msg = f"batch_size must be >= 1, got {batch_size}"
            raise ValueError(msg)
        if not clauses:
            return UpsertReport(inserted=0, unchanged=0)

        # Deduplicate within the incoming payload first and fail fast on in-batch conflicts.
        deduped_rows: list[dict[str, Any]] = []
        seen_hashes: dict[str, str] = {}
        in_batch_conflicts: list[str] = []
        in_batch_unchanged = 0

        for item in clauses:
            row = item.to_row()
            cid = item.clause_id
            incoming_hash = str(row["text_hash"])
            if cid in seen_hashes:
                if seen_hashes[cid] != incoming_hash:
                    in_batch_conflicts.append(cid)
                else:
                    in_batch_unchanged += 1
                continue
            seen_hashes[cid] = incoming_hash
            deduped_rows.append(row)

        if in_batch_conflicts:
            conflict_ids = sorted(set(in_batch_conflicts))
            raise DataIntegrityError(
                "Duplicate clause_id(s) with conflicting text_hash in batch: "
                f"{', '.join(conflict_ids)}",
                details={
                    "conflict_clause_ids": conflict_ids,
                    "conflict_count": len(conflict_ids),
                },
            )

        inserted_total = 0
        unchanged_total = in_batch_unchanged
        conflict_ids_all: list[str] = []

        for offset in range(0, len(deduped_rows), batch_size):
            batch = deduped_rows[offset : offset + batch_size]
            stmt = (
                pg_insert(Clause)
                .values(batch)
                .on_conflict_do_nothing(index_elements=[Clause.clause_id])
                .returning(Clause.clause_id)
            )
            try:
                inserted_ids = set((await self._session.execute(stmt)).scalars().all())
            except IntegrityError as exc:
                raise DataIntegrityError(
                    f"Clause batch violates a database integrity constraint: {exc.orig}",
                    details={"batch_offset": offset, "batch_size": len(batch)},
                ) from exc

            inserted_total += len(inserted_ids)
            skipped = [row for row in batch if row["clause_id"] not in inserted_ids]
            if not skipped:
                continue

            skipped_ids = [str(row["clause_id"]) for row in skipped]
            existing_stmt = select(Clause.clause_id, Clause.text_hash).where(
                Clause.clause_id.in_(skipped_ids)
            )
            existing_rows = (await self._session.execute(existing_stmt)).all()
            existing_hashes: dict[str, str] = {
                clause_id: text_hash for clause_id, text_hash in existing_rows
            }

            for row in skipped:
                cid = str(row["clause_id"])
                if existing_hashes.get(cid) == row["text_hash"]:
                    unchanged_total += 1
                else:
                    conflict_ids_all.append(cid)

        if conflict_ids_all:
            sorted_conflicts = sorted(conflict_ids_all)
            raise DataIntegrityError(
                "Refusing to overwrite immutable clause(s) with different text_hash: "
                f"{', '.join(sorted_conflicts)}. Create a new policy version instead.",
                details={
                    "conflict_clause_ids": sorted_conflicts,
                    "conflict_count": len(sorted_conflicts),
                },
            )

        return UpsertReport(inserted=inserted_total, unchanged=unchanged_total)

    async def get(self, clause_id: str) -> Clause:
        """Return the ``Clause`` for *clause_id* or raise ``NotFoundError``."""
        clause = await self._session.get(Clause, clause_id)
        if clause is None:
            raise NotFoundError(
                f"Clause not found: {clause_id}",
                details={"clause_id": clause_id},
            )
        return clause

    async def children(self, clause_id: str) -> list[Clause]:
        """Return direct children of *clause_id* ordered by page and section path."""
        stmt = (
            select(Clause)
            .where(Clause.parent_clause_id == clause_id)
            .order_by(Clause.page_start, Clause.section_path, Clause.clause_id)
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def tree(self, policy_product_id: uuid.UUID) -> list[ClauseTreeNode]:
        """Load every clause for *policy_product_id* in one query and build the tree."""
        stmt = (
            select(Clause)
            .where(Clause.policy_product_id == policy_product_id)
            .order_by(Clause.page_start, Clause.section_path, Clause.clause_id)
        )
        clauses = list((await self._session.execute(stmt)).scalars().all())
        return build_clause_tree(clauses)


class IngestionRunRepo:
    """Async repository for ``ingestion_run`` audit records."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, run_id: uuid.UUID) -> IngestionRun:
        """Return the ``IngestionRun`` for *run_id* or raise ``NotFoundError``."""
        run = await self._session.get(IngestionRun, run_id)
        if run is None:
            raise NotFoundError(
                f"Ingestion run not found: {run_id}",
                details={"run_id": str(run_id)},
            )
        return run

    async def start(
        self,
        *,
        policy_product_id: uuid.UUID,
        kind: IngestionRunKind,
    ) -> IngestionRun:
        """Create and flush a new ``running`` ingestion run."""
        run = IngestionRun(
            id=uuid.uuid4(),
            policy_product_id=policy_product_id,
            kind=kind,
            status=IngestionRunStatus.RUNNING,
            started_at=datetime.now(UTC),
            counts={},
            llm_calls=0,
            cost_usd=Decimal("0"),
        )
        self._session.add(run)
        await self._session.flush()
        return run

    async def finish(
        self,
        run_id: uuid.UUID,
        *,
        counts: dict[str, int] | None = None,
        llm_calls: int = 0,
        cost_usd: Decimal = Decimal("0"),
    ) -> IngestionRun:
        """Mark an ingestion run as ``succeeded`` with final counts and spend."""
        run = await self.get(run_id)
        run.status = IngestionRunStatus.SUCCEEDED
        run.finished_at = datetime.now(UTC)
        run.counts = dict(counts) if counts is not None else {}
        run.llm_calls = llm_calls
        run.cost_usd = cost_usd
        run.error = None
        await self._session.flush()
        return run

    async def fail(
        self,
        run_id: uuid.UUID,
        *,
        error: str,
        counts: dict[str, int] | None = None,
        llm_calls: int = 0,
        cost_usd: Decimal = Decimal("0"),
    ) -> IngestionRun:
        """Mark an ingestion run as ``failed`` with an error summary."""
        run = await self.get(run_id)
        run.status = IngestionRunStatus.FAILED
        run.finished_at = datetime.now(UTC)
        run.error = error
        if counts is not None:
            run.counts = dict(counts)
        run.llm_calls = llm_calls
        run.cost_usd = cost_usd
        await self._session.flush()
        return run
