"""PostgreSQL 19 integration tests (migrations, repositories, constraints, CLI)."""

from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DataError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from typer.testing import CliRunner

from proviso import cli
from proviso.config import get_settings, load_settings
from proviso.errors import DataIntegrityError, NotFoundError
from proviso.store import (
    Clause,
    ClauseInput,
    ClauseRepo,
    ClauseType,
    DocKind,
    IngestionRunKind,
    IngestionRunRepo,
    IngestionRunStatus,
    PolicyProduct,
    PolicyRepo,
    SourceDocument,
    TypeSource,
    UpsertReport,
    check_database_schema,
    downgrade_database,
    get_current_revision,
    ping_database,
    session_scope,
    sha256_text,
    upgrade_database,
)

pytestmark = pytest.mark.integration

runner = CliRunner()


def test_migrations_upgrade_downgrade_upgrade_roundtrip(postgres_dsn: str) -> None:
    downgrade_database(postgres_dsn, revision="base")
    upgrade_database(postgres_dsn, revision="head")
    check_database_schema(postgres_dsn)


def test_cli_db_ping_current_and_check_against_real_postgres(
    postgres_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_POSTGRES__DSN", postgres_dsn)
    get_settings.cache_clear()

    ping_res = runner.invoke(cli.app, ["db", "ping"])
    assert ping_res.exit_code == 0
    assert "PostgreSQL 19" in ping_res.stdout

    current_res = runner.invoke(cli.app, ["db", "current"])
    assert current_res.exit_code == 0
    assert "0001_core_schema" in current_res.stdout

    check_res = runner.invoke(cli.app, ["db", "check"])
    assert check_res.exit_code == 0
    assert "Schema check OK" in check_res.stdout


async def test_ping_and_current_revision_helpers(
    postgres_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_POSTGRES__DSN", postgres_dsn)
    settings = load_settings(_env_file=None)

    server_version = await ping_database(settings)
    rev = await get_current_revision(settings)

    assert "PostgreSQL 19" in server_version
    assert rev == "0001_core_schema"


async def test_upsert_product_twice_keeps_one_row_and_updates_metadata(
    db_session: AsyncSession,
) -> None:
    repo = PolicyRepo(db_session)

    first_id = await repo.upsert_product(
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani (Draft)",
        effective_from=date(2025, 4, 1),
        irdai_standard_product=True,
    )
    second_id = await repo.upsert_product(
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health and Allied Insurance",
        product_name="Arogya Sanjeevani Policy",
        effective_from=date(2025, 4, 1),
        irdai_standard_product=True,
    )
    await db_session.commit()

    assert first_id == second_id
    count_res = await db_session.execute(select(func.count()).select_from(PolicyProduct))
    assert count_res.scalar_one() == 1

    stored = await repo.get_product(first_id)
    assert stored.product_name == "Arogya Sanjeevani Policy"
    assert stored.insurer == "Star Health and Allied Insurance"


async def test_add_source_document_is_idempotent_on_sha256(
    db_session: AsyncSession,
) -> None:
    repo = PolicyRepo(db_session)
    product_id = await repo.upsert_product(
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
    )
    doc_hash = sha256_text("arogya-sanjeevani-pdf-bytes")

    doc_id_1 = await repo.add_source_document(
        policy_product_id=product_id,
        doc_kind=DocKind.WORDING,
        sha256=doc_hash,
        source_url="https://example.insurer.in/arogya-sanjeevani.pdf",
        file_name="arogya_sanjeevani_v4.pdf",
        page_count=32,
    )
    doc_id_2 = await repo.add_source_document(
        policy_product_id=product_id,
        doc_kind=DocKind.WORDING,
        sha256=doc_hash,
        source_url="https://example.insurer.in/arogya-sanjeevani-mirror.pdf",
        file_name="duplicate.pdf",
        page_count=99,
    )
    await db_session.commit()

    assert doc_id_1 == doc_id_2
    count_res = await db_session.execute(select(func.count()).select_from(SourceDocument))
    assert count_res.scalar_one() == 1


async def test_clause_upsert_many_idempotent_and_batched(
    db_session: AsyncSession,
) -> None:
    policy_repo = PolicyRepo(db_session)
    clause_repo = ClauseRepo(db_session)
    product_id = await policy_repo.upsert_product(
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
    )
    doc_id = await policy_repo.add_source_document(
        policy_product_id=product_id,
        doc_kind=DocKind.WORDING,
        sha256=sha256_text("wording-v4"),
        source_url="https://example.insurer.in/v4.pdf",
        file_name="v4.pdf",
        page_count=32,
    )

    items = [
        ClauseInput(
            clause_id="SHAHLIP26045V042526/v4/4",
            policy_product_id=product_id,
            source_document_id=doc_id,
            section_path="4",
            number="4",
            heading="Coverage",
            clause_type=ClauseType.BENEFIT,
            doc_kind=DocKind.WORDING,
            text="Hospitalization expenses are covered up to Sum Insured.",
            page_start=5,
            page_end=5,
        ),
        ClauseInput(
            clause_id="SHAHLIP26045V042526/v4/4.1",
            policy_product_id=product_id,
            source_document_id=doc_id,
            parent_clause_id="SHAHLIP26045V042526/v4/4",
            section_path="4.1",
            number="4.1",
            heading="Room Rent",
            clause_type=ClauseType.SUB_LIMIT,
            doc_kind=DocKind.WORDING,
            text="Room rent up to 2% of Sum Insured subject to max INR 5,000 per day.",
            page_start=5,
            page_end=5,
            bbox={"page": 5, "l": 72.0, "t": 120.0, "r": 540.0, "b": 210.0},
        ),
        ClauseInput(
            clause_id="SHAHLIP26045V042526/v4/7.1",
            policy_product_id=product_id,
            source_document_id=doc_id,
            section_path="7.1",
            number="Excl01",
            heading="Pre-Existing Diseases",
            clause_type=ClauseType.WAITING_PERIOD,
            doc_kind=DocKind.WORDING,
            text="Expenses related to treatment of a Pre-Existing Disease are excluded for 36 months.",
            page_start=12,
            page_end=12,
            irdai_excl_code="Excl01",
            type_source=TypeSource.RULE,
            type_confidence=1.0,
        ),
    ]

    first = await clause_repo.upsert_many(items, batch_size=2)
    await db_session.commit()
    assert first == UpsertReport(inserted=3, unchanged=0)

    second = await clause_repo.upsert_many(items, batch_size=2)
    await db_session.commit()
    assert second == UpsertReport(inserted=0, unchanged=3)

    fetched = await clause_repo.get("SHAHLIP26045V042526/v4/4.1")
    assert fetched.bbox == {"page": 5, "l": 72.0, "t": 120.0, "r": 540.0, "b": 210.0}

    with pytest.raises(NotFoundError):
        await clause_repo.get("SHAHLIP26045V042526/v4/does-not-exist")


async def test_clause_same_id_with_different_text_raises_data_integrity_error(
    db_engine: AsyncEngine,
) -> None:
    async with session_scope(engine=db_engine) as session:
        policy_repo = PolicyRepo(session)
        clause_repo = ClauseRepo(session)
        product_id = await policy_repo.upsert_product(
            uin="SHAHLIP26045V042526",
            version="v4",
            insurer="Star Health",
            product_name="Arogya Sanjeevani Policy",
        )
        doc_id = await policy_repo.add_source_document(
            policy_product_id=product_id,
            doc_kind=DocKind.WORDING,
            sha256=sha256_text("v4-immutable-doc"),
            source_url="https://example.insurer.in/v4.pdf",
            file_name="v4.pdf",
            page_count=32,
        )
        await clause_repo.upsert_many(
            [
                ClauseInput(
                    clause_id="SHAHLIP26045V042526/v4/4.1",
                    policy_product_id=product_id,
                    source_document_id=doc_id,
                    section_path="4.1",
                    number="4.1",
                    clause_type=ClauseType.SUB_LIMIT,
                    doc_kind=DocKind.WORDING,
                    text="Original canonical wording.",
                    page_start=5,
                    page_end=5,
                )
            ]
        )

    conflicting = [
        ClauseInput(
            clause_id="SHAHLIP26045V042526/v4/4.1",
            policy_product_id=product_id,
            source_document_id=doc_id,
            section_path="4.1",
            number="4.1",
            clause_type=ClauseType.SUB_LIMIT,
            doc_kind=DocKind.WORDING,
            text="Silently altered wording!",
            page_start=5,
            page_end=5,
        )
    ]

    async def _attempt_overwrite() -> None:
        async with session_scope(engine=db_engine) as session:
            await ClauseRepo(session).upsert_many(conflicting)

    with pytest.raises(DataIntegrityError) as exc_info:
        await _attempt_overwrite()

    assert exc_info.value.code == "data_integrity_error"
    assert exc_info.value.details["conflict_clause_ids"] == ["SHAHLIP26045V042526/v4/4.1"]

    async with session_scope(engine=db_engine) as session:
        stored = await ClauseRepo(session).get("SHAHLIP26045V042526/v4/4.1")
        assert stored.text == "Original canonical wording."


async def test_new_policy_version_coexists_without_overwriting_old(
    db_session: AsyncSession,
) -> None:
    policy_repo = PolicyRepo(db_session)
    clause_repo = ClauseRepo(db_session)

    v4_pid = await policy_repo.upsert_product(
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
    )
    v4_doc = await policy_repo.add_source_document(
        policy_product_id=v4_pid,
        doc_kind=DocKind.WORDING,
        sha256=sha256_text("v4-pdf"),
        source_url="https://example.insurer.in/v4.pdf",
        file_name="v4.pdf",
        page_count=32,
    )
    v5_pid = await policy_repo.upsert_product(
        uin="SHAHLIP26045V042526",
        version="v5",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
    )
    v5_doc = await policy_repo.add_source_document(
        policy_product_id=v5_pid,
        doc_kind=DocKind.WORDING,
        sha256=sha256_text("v5-pdf"),
        source_url="https://example.insurer.in/v5.pdf",
        file_name="v5.pdf",
        page_count=34,
    )

    await clause_repo.upsert_many(
        [
            ClauseInput(
                clause_id="SHAHLIP26045V042526/v4/4.1",
                policy_product_id=v4_pid,
                source_document_id=v4_doc,
                section_path="4.1",
                number="4.1",
                clause_type=ClauseType.SUB_LIMIT,
                doc_kind=DocKind.WORDING,
                text="v4 room rent wording",
                page_start=5,
                page_end=5,
            ),
            ClauseInput(
                clause_id="SHAHLIP26045V042526/v5/4.1",
                policy_product_id=v5_pid,
                source_document_id=v5_doc,
                section_path="4.1",
                number="4.1",
                clause_type=ClauseType.SUB_LIMIT,
                doc_kind=DocKind.WORDING,
                text="v5 updated room rent wording",
                page_start=5,
                page_end=5,
            ),
        ]
    )
    await db_session.commit()

    c_v4 = await clause_repo.get("SHAHLIP26045V042526/v4/4.1")
    c_v5 = await clause_repo.get("SHAHLIP26045V042526/v5/4.1")
    assert c_v4.text == "v4 room rent wording"
    assert c_v5.text == "v5 updated room rent wording"
    assert c_v4.policy_product_id != c_v5.policy_product_id


async def test_clause_tree_and_children_queries(db_session: AsyncSession) -> None:
    policy_repo = PolicyRepo(db_session)
    clause_repo = ClauseRepo(db_session)
    product_id = await policy_repo.upsert_product(
        uin="HDFHLIP26058V082526",
        version="v8",
        insurer="HDFC ERGO",
        product_name="my: Optima Secure",
    )
    doc_id = await policy_repo.add_source_document(
        policy_product_id=product_id,
        doc_kind=DocKind.WORDING,
        sha256=sha256_text("optima-secure-v8"),
        source_url="https://example.insurer.in/optima.pdf",
        file_name="optima.pdf",
        page_count=48,
    )

    await clause_repo.upsert_many(
        [
            ClauseInput(
                clause_id="HDFHLIP26058V082526/v8/B",
                policy_product_id=product_id,
                source_document_id=doc_id,
                section_path="B",
                number="B",
                heading="Benefits",
                clause_type=ClauseType.BENEFIT,
                doc_kind=DocKind.WORDING,
                text="Section B benefits overview.",
                page_start=10,
                page_end=10,
            ),
            ClauseInput(
                clause_id="HDFHLIP26058V082526/v8/B.1",
                policy_product_id=product_id,
                source_document_id=doc_id,
                parent_clause_id="HDFHLIP26058V082526/v8/B",
                section_path="B.1",
                number="B.1",
                heading="In-patient Care",
                clause_type=ClauseType.BENEFIT,
                doc_kind=DocKind.WORDING,
                text="In-patient hospitalization cover.",
                page_start=10,
                page_end=11,
            ),
            ClauseInput(
                clause_id="HDFHLIP26058V082526/v8/B.1.1",
                policy_product_id=product_id,
                source_document_id=doc_id,
                parent_clause_id="HDFHLIP26058V082526/v8/B.1",
                section_path="B.1.1",
                number="B.1.1",
                heading="ICU Charges",
                clause_type=ClauseType.BENEFIT,
                doc_kind=DocKind.WORDING,
                text="ICU charges covered at actuals.",
                page_start=11,
                page_end=11,
            ),
        ]
    )
    await db_session.commit()

    roots = await clause_repo.tree(product_id)
    assert len(roots) == 1
    assert roots[0].clause.clause_id == "HDFHLIP26058V082526/v8/B"
    assert [c.clause.clause_id for c in roots[0].children] == ["HDFHLIP26058V082526/v8/B.1"]
    assert [c.clause.clause_id for c in roots[0].children[0].children] == [
        "HDFHLIP26058V082526/v8/B.1.1"
    ]

    direct_children = await clause_repo.children("HDFHLIP26058V082526/v8/B")
    assert [c.clause_id for c in direct_children] == ["HDFHLIP26058V082526/v8/B.1"]


async def test_ingestion_run_lifecycle_succeed_and_fail(db_session: AsyncSession) -> None:
    policy_repo = PolicyRepo(db_session)
    run_repo = IngestionRunRepo(db_session)
    product_id = await policy_repo.upsert_product(
        uin="NIAHLIP25040V102425",
        version="v10",
        insurer="New India Assurance",
        product_name="New India Mediclaim",
    )

    ok_run = await run_repo.start(policy_product_id=product_id, kind=IngestionRunKind.CLAUSES)
    assert ok_run.status == IngestionRunStatus.RUNNING
    assert ok_run.finished_at is None

    finished = await run_repo.finish(
        ok_run.id,
        counts={"inserted": 142, "unchanged": 0},
        llm_calls=4,
        cost_usd=Decimal("0.001250"),
    )
    assert finished.status == IngestionRunStatus.SUCCEEDED
    assert finished.finished_at is not None
    assert finished.counts == {"inserted": 142, "unchanged": 0}
    assert finished.llm_calls == 4
    assert finished.cost_usd == Decimal("0.001250")
    assert finished.error is None

    bad_run = await run_repo.start(policy_product_id=product_id, kind=IngestionRunKind.PARSE)
    failed = await run_repo.fail(bad_run.id, error="PDF missing text layer", llm_calls=0)
    await db_session.commit()

    assert failed.status == IngestionRunStatus.FAILED
    assert failed.finished_at is not None
    assert failed.error == "PDF missing text layer"


async def test_postgres_enum_rejects_invalid_clause_type_and_check_rejects_bad_excl_code(
    db_session: AsyncSession,
) -> None:
    policy_repo = PolicyRepo(db_session)
    product_id = await policy_repo.upsert_product(
        uin="SHAHLIP26045V042526",
        version="v4",
        insurer="Star Health",
        product_name="Arogya Sanjeevani Policy",
    )
    doc_id = await policy_repo.add_source_document(
        policy_product_id=product_id,
        doc_kind=DocKind.WORDING,
        sha256=sha256_text("enum-check-doc"),
        source_url="https://example.insurer.in/v4.pdf",
        file_name="v4.pdf",
        page_count=10,
    )
    await db_session.commit()

    with pytest.raises(DataError):
        await db_session.execute(
            text(
                "INSERT INTO clause ("
                "clause_id, policy_product_id, source_document_id, section_path, number, "
                "clause_type, doc_kind, text, text_hash, page_start, page_end"
                ") VALUES ("
                "'BAD/v1/1', :pid, :did, '1', '1', "
                "'not_a_real_clause_type', 'wording', 'body', :h, 1, 1"
                ")"
            ),
            {"pid": product_id, "did": doc_id, "h": sha256_text("body")},
        )
    await db_session.rollback()

    bad_clause = Clause(
        clause_id="BAD/v1/2",
        policy_product_id=product_id,
        source_document_id=doc_id,
        section_path="7.99",
        number="Excl999",
        clause_type=ClauseType.EXCLUSION,
        doc_kind=DocKind.WORDING,
        text="Bad exclusion code",
        text_hash=sha256_text("Bad exclusion code"),
        page_start=2,
        page_end=2,
        irdai_excl_code="Excl999",
    )
    db_session.add(bad_clause)
    with pytest.raises(IntegrityError):
        await db_session.flush()
    await db_session.rollback()
