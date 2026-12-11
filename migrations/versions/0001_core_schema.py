"""Create core schema: policy_product, source_document, clause, ingestion_run.

Revision ID: 0001_core_schema
Revises:
Create Date: 2026-12-09 00:00:00.000000+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Connection

revision: str = "0001_core_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen historical enum definitions (never import live app enums into migrations).
DOC_KIND_ENUM: sa.types.TypeEngine[str] = postgresql.ENUM(
    "wording",
    "cis",
    "rider",
    "endorsement",
    name="doc_kind",
    create_type=False,
)
CLAUSE_TYPE_ENUM: sa.types.TypeEngine[str] = postgresql.ENUM(
    "definition",
    "benefit",
    "exclusion",
    "waiting_period",
    "sub_limit",
    "co_pay",
    "condition",
    "claim_procedure",
    "general",
    "annexure_list",
    "bonus_restoration",
    "continuity_moratorium",
    name="clause_type",
    create_type=False,
)
TYPE_SOURCE_ENUM: sa.types.TypeEngine[str] = postgresql.ENUM(
    "rule",
    "llm",
    "human",
    name="type_source",
    create_type=False,
)
INGESTION_RUN_KIND_ENUM: sa.types.TypeEngine[str] = postgresql.ENUM(
    "parse",
    "clauses",
    "enrich",
    "params",
    name="ingestion_run_kind",
    create_type=False,
)
INGESTION_RUN_STATUS_ENUM: sa.types.TypeEngine[str] = postgresql.ENUM(
    "running",
    "succeeded",
    "failed",
    name="ingestion_run_status",
    create_type=False,
)

_ALL_ENUMS: tuple[postgresql.ENUM, ...] = (
    DOC_KIND_ENUM,
    CLAUSE_TYPE_ENUM,
    TYPE_SOURCE_ENUM,
    INGESTION_RUN_KIND_ENUM,
    INGESTION_RUN_STATUS_ENUM,
)


def upgrade() -> None:
    """Create the five native PostgreSQL enums and four core M1.1 tables."""
    bind: Connection = op.get_bind()
    for enum_type in _ALL_ENUMS:
        enum_type.create(bind, checkfirst=True)

    op.create_table(
        "policy_product",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("uin", sa.String(length=64), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("insurer", sa.String(length=128), nullable=False),
        sa.Column("product_name", sa.String(length=256), nullable=False),
        sa.Column("effective_from", sa.Date(), nullable=True),
        sa.Column("effective_to", sa.Date(), nullable=True),
        sa.Column(
            "irdai_standard_product",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_policy_product"),
        sa.UniqueConstraint("uin", "version", name="uq_policy_product_uin_version"),
    )

    op.create_table(
        "source_document",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("policy_product_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("doc_kind", DOC_KIND_ENUM, nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("file_name", sa.String(length=256), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False),
        sa.Column("parsed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(
            "char_length(sha256) = 64",
            name="ck_source_document_sha256_length",
        ),
        sa.CheckConstraint(
            "page_count >= 0",
            name="ck_source_document_page_count_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["policy_product_id"],
            ["policy_product.id"],
            name="fk_source_document_policy_product_id_policy_product",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_source_document"),
        sa.UniqueConstraint("sha256", name="uq_source_document_sha256"),
    )
    op.create_index(
        "ix_source_document_policy_product_id",
        "source_document",
        ["policy_product_id"],
        unique=False,
    )

    op.create_table(
        "clause",
        sa.Column("clause_id", sa.String(length=128), nullable=False),
        sa.Column("policy_product_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("parent_clause_id", sa.String(length=128), nullable=True),
        sa.Column("section_path", sa.String(length=256), nullable=False),
        sa.Column("number", sa.String(length=64), nullable=False),
        sa.Column("heading", sa.String(length=512), nullable=True),
        sa.Column("clause_type", CLAUSE_TYPE_ENUM, nullable=False),
        sa.Column("doc_kind", DOC_KIND_ENUM, nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=False),
        sa.Column("page_end", sa.Integer(), nullable=False),
        sa.Column("bbox", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("irdai_excl_code", sa.String(length=16), nullable=True),
        sa.Column(
            "type_source",
            TYPE_SOURCE_ENUM,
            nullable=False,
            server_default=sa.text("'rule'"),
        ),
        sa.Column("type_confidence", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(
            "char_length(text_hash) = 64",
            name="ck_clause_text_hash_length",
        ),
        sa.CheckConstraint(
            r"irdai_excl_code IS NULL OR irdai_excl_code ~ '^Excl\d{2}$'",
            name="ck_clause_irdai_excl_code_format",
        ),
        sa.CheckConstraint(
            "page_start >= 1 AND page_end >= page_start",
            name="ck_clause_page_range_valid",
        ),
        sa.CheckConstraint(
            "type_confidence IS NULL OR (type_confidence >= 0.0 AND type_confidence <= 1.0)",
            name="ck_clause_type_confidence_range",
        ),
        sa.ForeignKeyConstraint(
            ["parent_clause_id"],
            ["clause.clause_id"],
            name="fk_clause_parent_clause_id_clause",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["policy_product_id"],
            ["policy_product.id"],
            name="fk_clause_policy_product_id_policy_product",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["source_document_id"],
            ["source_document.id"],
            name="fk_clause_source_document_id_source_document",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("clause_id", name="pk_clause"),
    )
    op.create_index(
        "ix_clause_parent_clause_id",
        "clause",
        ["parent_clause_id"],
        unique=False,
    )
    op.create_index(
        "ix_clause_policy_product_id_clause_type",
        "clause",
        ["policy_product_id", "clause_type"],
        unique=False,
    )

    op.create_table(
        "ingestion_run",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("policy_product_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kind", INGESTION_RUN_KIND_ENUM, nullable=False),
        sa.Column(
            "status",
            INGESTION_RUN_STATUS_ENUM,
            nullable=False,
            server_default=sa.text("'running'"),
        ),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "counts",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "llm_calls",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "cost_usd",
            sa.Numeric(precision=10, scale=6),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("error", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["policy_product_id"],
            ["policy_product.id"],
            name="fk_ingestion_run_policy_product_id_policy_product",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingestion_run"),
    )
    op.create_index(
        "ix_ingestion_run_policy_product_id",
        "ingestion_run",
        ["policy_product_id"],
        unique=False,
    )


def downgrade() -> None:
    """Drop all four M1.1 tables and their five native PostgreSQL enums."""
    op.drop_index("ix_ingestion_run_policy_product_id", table_name="ingestion_run")
    op.drop_table("ingestion_run")

    op.drop_index("ix_clause_policy_product_id_clause_type", table_name="clause")
    op.drop_index("ix_clause_parent_clause_id", table_name="clause")
    op.drop_table("clause")

    op.drop_index("ix_source_document_policy_product_id", table_name="source_document")
    op.drop_table("source_document")

    op.drop_table("policy_product")

    bind: Connection = op.get_bind()
    for enum_type in reversed(_ALL_ENUMS):
        enum_type.drop(bind, checkfirst=True)
