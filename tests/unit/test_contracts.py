import inspect
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
import sqlglot
from pydantic import BaseModel, ValidationError
from sqlglot import exp

from src.core import errors, schemas
from src.core.constants import (
    BIOMARKER_UNITS,
    REF_RANGES,
    SCHEMA_COLUMNS,
    SHARED,
    TENANT_NAMES,
    TENANT_PREFIX,
    TENANTS,
)
from src.core.errors import AegisError, LLMUnavailableError
from src.core.schemas import BiomarkerName, Passage, RDLPrognosis, Scope, TenantContext, TenantID
from src.core.testing import FakeLLM, HashEmbedder, make_ctx

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_SQL = REPO_ROOT / "src" / "data" / "schema.sql"
SUBPROCESS_TIMEOUT_S = 60

MODEL_NAMES = {
    "TenantContext",
    "PipelineStepEvent",
    "Document",
    "Passage",
    "RetrievalResult",
    "Biomarker",
    "LabExtractionResult",
    "Triple",
    "RDLPrognosis",
    "SQLResult",
    "ChartDataset",
    "SQLChartResponse",
    "ClinicalQueryResponse",
}


def _passage(**extra) -> Passage:
    return Passage(doc_id="A-PROT-01", tenant_id="Clinic_A", text="t", score=0.5, source="protocol", **extra)


def _prognosis(risk: float) -> RDLPrognosis:
    return RDLPrognosis(
        tenant_id="Clinic_A", patient_id="A-0001", readmission_risk=risk, label="High", model="rdl"
    )


def _create_table_columns(sql: str) -> dict[str, list[str]]:
    tables = {}
    for statement in re.findall(r"CREATE\s+TABLE\b.*?\)\s*;", sql, flags=re.IGNORECASE | re.DOTALL):
        schema = sqlglot.parse_one(statement, read="postgres").this
        tables[schema.this.name] = [col.name for col in schema.expressions if isinstance(col, exp.ColumnDef)]
    return tables


@pytest.mark.parametrize("tenant", ["clinic_a", "Clinic_C", "SHARED"])
def test_tenant_literal_rejects_others(tenant):
    with pytest.raises(ValidationError):
        TenantContext(tenant_id=tenant, trace_id="t")


def test_models_frozen_and_forbid_extra():
    passage = _passage()
    with pytest.raises(ValidationError):
        passage.score = 0.9
    with pytest.raises(ValidationError):
        _passage(extra=1)

    models = {
        name: obj
        for name, obj in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(obj, BaseModel) and obj is not BaseModel and not name.startswith("_")
    }
    assert set(models) == MODEL_NAMES
    for model in models.values():
        assert model.model_config.get("frozen") is True, model.__name__
        assert model.model_config.get("extra") == "forbid", model.__name__


def test_risk_bounds():
    for bad in (1.01, -0.01):
        with pytest.raises(ValidationError):
            _prognosis(bad)
    assert _prognosis(0.0).readmission_risk == 0.0
    assert _prognosis(1.0).readmission_risk == 1.0


def test_schema_columns_match_sql():
    if not SCHEMA_SQL.exists():
        pytest.skip("src/data/schema.sql does not exist yet")
    assert _create_table_columns(SCHEMA_SQL.read_text(encoding="utf-8")) == SCHEMA_COLUMNS


def test_fake_llm_records_and_exhausts():
    replies = ["first", "second"]
    llm = FakeLLM(replies)
    ctx = make_ctx()
    messages = [{"role": "user", "content": "hello"}]

    assert llm.chat(ctx, messages, json_mode=True) == "first"
    assert llm.chat_vision(ctx, "read the report", b"\x89PNG", "image/png") == "second"
    assert len(llm.calls) == 2
    assert llm.calls[0]["ctx"] == ctx
    assert llm.calls[0]["messages"] == messages
    assert llm.calls[1]["prompt"] == "read the report"
    assert replies == ["first", "second"]

    with pytest.raises(LLMUnavailableError):
        llm.chat(ctx, messages)
    assert len(llm.calls) == 3


def test_hash_embedder_deterministic_normalised():
    embedder = HashEmbedder(dim=32)
    first, again, other = embedder.embed(["low hemoglobin", "low hemoglobin", "high glucose"])

    assert first == again
    assert HashEmbedder(dim=32).embed(["low hemoglobin"]) == [first]
    assert embedder.dim == 32
    assert len(first) == 32
    assert HashEmbedder().dim == 64
    for vector in (first, other, embedder.embed([""])[0]):
        assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, abs_tol=1e-6)
    assert first != other

    # str hashes differ between processes; the embedding must not.
    code = (
        "from src.core.testing import HashEmbedder; "
        "print(HashEmbedder(dim=32).embed(['low hemoglobin'])[0])"
    )
    child = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONHASHSEED": "random"},
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=True,
    )
    assert child.stdout.strip() == str(first)


def test_biomarker_tables_consistent():
    assert set(BIOMARKER_UNITS) == set(REF_RANGES) == set(get_args(BiomarkerName))


def test_tenant_tables_consistent():
    assert TENANTS == get_args(TenantID)
    assert get_args(Scope) == (*TENANTS, SHARED)
    assert set(TENANT_PREFIX) == set(TENANT_NAMES) == set(TENANTS)


def test_make_ctx_builds_test_context():
    ctx = make_ctx()
    assert (ctx.tenant_id, ctx.trace_id, ctx.mode) == ("Clinic_A", "test-trace", "AIRGAPPED_LOCAL")
    other = make_ctx("Clinic_B", "CLOUD_NIM")
    assert (other.tenant_id, other.trace_id, other.mode) == ("Clinic_B", "test-trace", "CLOUD_NIM")


def test_errors_subclass_aegis_error():
    names = [
        "TenantError",
        "CrossTenantAccessError",
        "UnsafeSQLError",
        "VisionParseError",
        "LLMUnavailableError",
    ]
    assert issubclass(AegisError, Exception)
    for name in names:
        assert issubclass(getattr(errors, name), AegisError), name
