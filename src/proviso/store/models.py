"""Typed SQLAlchemy 2.1 ORM models for Proviso's canonical Postgres store."""

import re
import uuid
from datetime import date, datetime
from decimal import Decimal
from enum import Enum, StrEnum
from typing import Any

import sqlalchemy as sa
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

IRDAI_EXCL_CODE_PATTERN: re.Pattern[str] = re.compile(r"^Excl\d{2}$")


def validate_irdai_excl_code(code: str | None) -> str | None:
    """Validate an optional IRDAI standard exclusion code (e.g. ``Excl01``)."""
    if code is None:
        return None
    if not IRDAI_EXCL_CODE_PATTERN.match(code):
        msg = f"Invalid IRDAI exclusion code {code!r}; expected pattern '^Excl\\d{{2}}$'."
        raise ValueError(msg)
    return code


def _enum_values(enum_cls: type[Enum]) -> list[str]:
    """Return string values of a ``StrEnum`` for PostgreSQL ENUM serialization."""
    return [str(member.value) for member in enum_cls]


class DocKind(StrEnum):
    """Kind of source policy document (DESIGN §3)."""

    WORDING = "wording"
    CIS = "cis"
    RIDER = "rider"
    ENDORSEMENT = "endorsement"


class ClauseType(StrEnum):
    """The 12 canonical semantic clause types (DESIGN §3)."""

    DEFINITION = "definition"
    BENEFIT = "benefit"
    EXCLUSION = "exclusion"
    WAITING_PERIOD = "waiting_period"
    SUB_LIMIT = "sub_limit"
    CO_PAY = "co_pay"
    CONDITION = "condition"
    CLAIM_PROCEDURE = "claim_procedure"
    GENERAL = "general"
    ANNEXURE_LIST = "annexure_list"
    BONUS_RESTORATION = "bonus_restoration"
    CONTINUITY_MORATORIUM = "continuity_moratorium"


class TypeSource(StrEnum):
    """Provenance of a clause's assigned ``clause_type``."""

    RULE = "rule"
    LLM = "llm"
    HUMAN = "human"


class IngestionRunKind(StrEnum):
    """Pipeline stage executed by an ``IngestionRun``."""

    PARSE = "parse"
    CLAUSES = "clauses"
    ENRICH = "enrich"
    PARAMS = "params"


class IngestionRunStatus(StrEnum):
    """Lifecycle status of an ``IngestionRun``."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


DOC_KIND_ENUM = postgresql.ENUM(
    DocKind,
    name="doc_kind",
    values_callable=_enum_values,
    create_type=True,
)
CLAUSE_TYPE_ENUM = postgresql.ENUM(
    ClauseType,
    name="clause_type",
    values_callable=_enum_values,
    create_type=True,
)
TYPE_SOURCE_ENUM = postgresql.ENUM(
    TypeSource,
    name="type_source",
    values_callable=_enum_values,
    create_type=True,
)
INGESTION_RUN_KIND_ENUM = postgresql.ENUM(
    IngestionRunKind,
    name="ingestion_run_kind",
    values_callable=_enum_values,
    create_type=True,
)
INGESTION_RUN_STATUS_ENUM = postgresql.ENUM(
    IngestionRunStatus,
    name="ingestion_run_status",
    values_callable=_enum_values,
    create_type=True,
)


class Base(DeclarativeBase):
    """Declarative base shared by all Proviso ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class PolicyProduct(Base):
    """An IRDAI-registered health insurance product at a specific wording version."""

    __tablename__ = "policy_product"
    __table_args__ = (UniqueConstraint("uin", "version"),)

    id: Mapped[uuid.UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    uin: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    insurer: Mapped[str] = mapped_column(String(128), nullable=False)
    product_name: Mapped[str] = mapped_column(String(256), nullable=False)
    effective_from: Mapped[date | None] = mapped_column(Date, nullable=True)
    effective_to: Mapped[date | None] = mapped_column(Date, nullable=True)
    irdai_standard_product: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=sa.false(),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class SourceDocument(Base):
    """A single PDF file ingested for a ``PolicyProduct``, keyed by SHA-256."""

    __tablename__ = "source_document"
    __table_args__ = (
        UniqueConstraint("sha256"),
        CheckConstraint("char_length(sha256) = 64", name="sha256_length"),
        CheckConstraint("page_count >= 0", name="page_count_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    policy_product_id: Mapped[uuid.UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("policy_product.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    doc_kind: Mapped[DocKind] = mapped_column(DOC_KIND_ENUM, nullable=False)
    # VARCHAR(64) + CHECK (char_length = 64) avoids Postgres CHAR/bpchar space padding
    # and keeps Alembic `compare_type=True` free of false-positive diffs.
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    file_name: Mapped[str] = mapped_column(String(256), nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False)
    parsed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class Clause(Base):
    """An immutable, citable policy clause belonging to one product version."""

    __tablename__ = "clause"
    __table_args__ = (
        Index("ix_clause_policy_product_id_clause_type", "policy_product_id", "clause_type"),
        CheckConstraint("char_length(text_hash) = 64", name="text_hash_length"),
        CheckConstraint(
            r"irdai_excl_code IS NULL OR irdai_excl_code ~ '^Excl\d{2}$'",
            name="irdai_excl_code_format",
        ),
        CheckConstraint(
            "page_start >= 1 AND page_end >= page_start",
            name="page_range_valid",
        ),
        CheckConstraint(
            "type_confidence IS NULL OR (type_confidence >= 0.0 AND type_confidence <= 1.0)",
            name="type_confidence_range",
        ),
    )

    clause_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    policy_product_id: Mapped[uuid.UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("policy_product.id", ondelete="RESTRICT"),
        nullable=False,
    )
    source_document_id: Mapped[uuid.UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("source_document.id", ondelete="RESTRICT"),
        nullable=False,
    )
    parent_clause_id: Mapped[str | None] = mapped_column(
        String(128),
        ForeignKey("clause.clause_id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )
    section_path: Mapped[str] = mapped_column(String(256), nullable=False)
    number: Mapped[str] = mapped_column(String(64), nullable=False)
    heading: Mapped[str | None] = mapped_column(String(512), nullable=True)
    clause_type: Mapped[ClauseType] = mapped_column(CLAUSE_TYPE_ENUM, nullable=False)
    doc_kind: Mapped[DocKind] = mapped_column(DOC_KIND_ENUM, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox: Mapped[dict[str, Any] | None] = mapped_column(
        postgresql.JSONB(astext_type=sa.Text()),
        nullable=True,
    )
    irdai_excl_code: Mapped[str | None] = mapped_column(String(16), nullable=True)
    type_source: Mapped[TypeSource] = mapped_column(
        TYPE_SOURCE_ENUM,
        nullable=False,
        default=TypeSource.RULE,
        server_default=sa.text("'rule'"),
    )
    type_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class IngestionRun(Base):
    """Audit record for one stage of policy ingestion (counts, quality report, LLM calls, cost)."""

    __tablename__ = "ingestion_run"

    id: Mapped[uuid.UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    policy_product_id: Mapped[uuid.UUID] = mapped_column(
        postgresql.UUID(as_uuid=True),
        ForeignKey("policy_product.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    kind: Mapped[IngestionRunKind] = mapped_column(INGESTION_RUN_KIND_ENUM, nullable=False)
    status: Mapped[IngestionRunStatus] = mapped_column(
        INGESTION_RUN_STATUS_ENUM,
        nullable=False,
        default=IngestionRunStatus.RUNNING,
        server_default=sa.text("'running'"),
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    counts: Mapped[dict[str, Any]] = mapped_column(
        postgresql.JSONB(astext_type=sa.Text()),
        nullable=False,
        default=dict,
        server_default=sa.text("'{}'::jsonb"),
    )
    llm_calls: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=sa.text("0"),
    )
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(10, 6),
        nullable=False,
        default=Decimal("0"),
        server_default=sa.text("0"),
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
