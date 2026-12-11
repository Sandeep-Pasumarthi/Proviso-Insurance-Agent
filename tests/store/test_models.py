"""Unit tests for ORM model metadata, enums, naming conventions, and tree builder."""

import uuid

import pytest
from sqlalchemy import CheckConstraint, ForeignKeyConstraint, PrimaryKeyConstraint, UniqueConstraint

from proviso.store import (
    Base,
    Clause,
    ClauseType,
    DocKind,
    IngestionRunKind,
    IngestionRunStatus,
    TypeSource,
    build_clause_tree,
    sha256_text,
    validate_irdai_excl_code,
)


def test_clause_type_has_exact_twelve_design_values() -> None:
    expected = {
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
    }

    actual = {member.value for member in ClauseType}
    assert len(ClauseType) == 12
    assert actual == expected


def test_other_enums_have_expected_values() -> None:
    assert {m.value for m in DocKind} == {"wording", "cis", "rider", "endorsement"}
    assert {m.value for m in TypeSource} == {"rule", "llm", "human"}
    assert {m.value for m in IngestionRunKind} == {"parse", "clauses", "enrich", "params"}
    assert {m.value for m in IngestionRunStatus} == {"running", "succeeded", "failed"}


def test_core_tables_and_constraint_naming_conventions() -> None:
    expected_tables = {"policy_product", "source_document", "clause", "ingestion_run"}
    assert expected_tables.issubset(set(Base.metadata.tables))

    for table_name in expected_tables:
        table = Base.metadata.tables[table_name]
        for constraint in table.constraints:
            name = constraint.name
            assert isinstance(name, str)
            assert name
            if isinstance(constraint, PrimaryKeyConstraint):
                assert name == f"pk_{table_name}"
            elif isinstance(constraint, ForeignKeyConstraint):
                assert name.startswith(f"fk_{table_name}_")
            elif isinstance(constraint, UniqueConstraint):
                assert name.startswith(f"uq_{table_name}_")
            elif isinstance(constraint, CheckConstraint):
                assert name.startswith(f"ck_{table_name}_")

        for index in table.indexes:
            assert isinstance(index.name, str)
            assert index.name.startswith(f"ix_{table_name}_")


@pytest.mark.parametrize("code", [None, "Excl01", "Excl04", "Excl18", "Excl99"])
def test_validate_irdai_excl_code_accepts_valid_codes(code: str | None) -> None:
    assert validate_irdai_excl_code(code) == code


@pytest.mark.parametrize(
    "bad_code",
    ["", "Excl", "Excl1", "Excl123", "excl01", "EXCL01", "Code-Excl01", "Excl 01"],
)
def test_validate_irdai_excl_code_rejects_invalid_codes(bad_code: str) -> None:
    with pytest.raises(ValueError, match="Invalid IRDAI exclusion code"):
        validate_irdai_excl_code(bad_code)


def test_build_clause_tree_pure_hierarchy() -> None:
    pid = uuid.uuid4()
    sid = uuid.uuid4()

    def _clause(cid: str, parent: str | None, path: str) -> Clause:
        text = f"Text for {cid}"
        return Clause(
            clause_id=cid,
            policy_product_id=pid,
            source_document_id=sid,
            parent_clause_id=parent,
            section_path=path,
            number=path,
            heading=f"Heading {path}",
            clause_type=ClauseType.BENEFIT,
            doc_kind=DocKind.WORDING,
            text=text,
            text_hash=sha256_text(text),
            page_start=1,
            page_end=1,
            type_source=TypeSource.RULE,
        )

    c_root = _clause("UIN/v4/4", None, "4")
    c_child = _clause("UIN/v4/4.1", "UIN/v4/4", "4.1")
    c_grandchild = _clause("UIN/v4/4.1.i", "UIN/v4/4.1", "4.1.i")
    c_orphan = _clause("UIN/v4/9.1", "UIN/v4/missing", "9.1")

    roots = build_clause_tree([c_root, c_child, c_grandchild, c_orphan])

    assert [node.clause.clause_id for node in roots] == ["UIN/v4/4", "UIN/v4/9.1"]
    assert [child.clause.clause_id for child in roots[0].children] == ["UIN/v4/4.1"]
    assert [gc.clause.clause_id for gc in roots[0].children[0].children] == ["UIN/v4/4.1.i"]
