"""The parts are built once when the gateway starts, each one by itself."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from gateway_client import ask, gateway_environment, streamed
from pipeline_fakes import TRIPLE, Part, fake_rag, passage

from src.api import deps as deps_module
from src.api.app import create_app
from src.core import settings as settings_module
from src.core.constants import TENANTS
from src.core.testing import FakeLLM, make_ctx
from src.rdl.model import ReadmissionGNN, TrainedModel, save_model

CTX = make_ctx("Clinic_A")
RETRIEVAL = deps_module._rag
MEMBERS = {"rag": "_rag", "predictor": "_predictor", "knowledge": "_knowledge"}


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with gateway_environment(monkeypatch, tmp_path):
        monkeypatch.setattr(deps_module, "_rag", RETRIEVAL)
        yield monkeypatch


def built():
    return create_app(llm=FakeLLM(["The answer."])).state.deps


def test_without_files_and_with_stubs_every_member_part_is_none_and_the_rest_is_there(environment):
    environment.setattr("src.rag.tenant_rag.TenantRAG", Part(NotImplementedError("M3")))

    deps = built()

    assert (deps.rag, deps.predictor, deps.knowledge) == (None, None, None)
    assert None not in (deps.llm, deps.run_sql, deps.rows, deps.redactor)


@pytest.mark.parametrize("name", MEMBERS)
@pytest.mark.parametrize(
    "error", [NotImplementedError("M3"), FileNotFoundError("x"), ImportError("x"), RuntimeError("secret")]
)
def test_a_part_that_cannot_be_built_is_none_and_the_others_are_built(environment, caplog, name, error):
    for part, build in MEMBERS.items():
        environment.setattr(deps_module, build, Part(error if part == name else part))

    deps = built()

    assert {part: getattr(deps, part) for part in MEMBERS} == {p: None if p == name else p for p in MEMBERS}
    assert type(error).__name__ in caplog.text and "secret" not in caplog.text


@pytest.mark.parametrize(
    "module, part",
    [
        ("src.rag.tenant_rag", "rag"),
        ("src.rdl.predict", "predictor"),
        ("src.atlaskv.context", "knowledge"),
        ("src.kg.build_triples", "knowledge"),
    ],
)
def test_a_module_that_cannot_be_imported_leaves_its_part_none(environment, module, part):
    environment.setitem(sys.modules, module, None)

    assert getattr(built(), part) is None


def test_the_retrieval_gets_the_configured_qdrant_and_the_embedder_and_calls_nobody(environment):
    environment.setenv("QDRANT_URL", "http://qdrant.invalid:6399")
    made = []
    environment.setattr(
        "src.rag.tenant_rag.TenantRAG", lambda client, embedder: made.append((client, embedder)) or "rag"
    )
    environment.setattr("socket.getaddrinfo", lambda *_, **__: pytest.fail("a server was called"))

    assert built().rag == "rag"
    ((client, embedder),) = made
    assert "qdrant.invalid" in client._client.rest_uri and embedder.dim == 384


def test_the_weights_of_the_models_folder_make_the_predictor(environment, tmp_path):
    environment.setenv("MODELS_DIR", str(tmp_path / "weights"))
    save_model(TrainedModel("Clinic_A", 42, ReadmissionGNN()), tmp_path / "weights")

    predictor = built().predictor

    rows = {table: [] for table in ("patients", "admissions", "lab_panels", "prescriptions")}
    assert predictor.predict(CTX, "A-0001", rows) is None


def test_the_triples_file_makes_the_knowledge(environment, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "triples.parquet"
    pq.write_table(pa.Table.from_pylist([TRIPLE.model_dump()]), path)
    environment.setenv("TRIPLES_PATH", str(path))

    triples, _ = built().knowledge.for_question(CTX, "What does Metformin do?", None)

    assert triples == [TRIPLE]


def test_a_triples_file_that_cannot_be_read_is_not_ready(environment, tmp_path):
    (tmp_path / "triples.parquet").write_bytes(b"not parquet")
    environment.setenv("TRIPLES_PATH", str(tmp_path / "triples.parquet"))

    assert built().knowledge is None


def test_the_parts_are_built_once_whatever_is_asked(environment):
    building = Part(lambda settings: fake_rag(passage()))
    building_knowledge = Part(NotImplementedError())
    environment.setattr(deps_module, "_rag", building)
    environment.setattr(deps_module, "_knowledge", building_knowledge)
    client = TestClient(create_app(llm=FakeLLM(["one", "two"])))

    for _ in range(2):
        _, result = streamed(ask(client))
        assert result["citations"][0]["doc_id"] == "PMQA-1"

    assert len(building.calls) == len(building_knowledge.calls) == 1


@pytest.mark.parametrize("tenant", TENANTS)
def test_the_rows_and_the_runner_use_the_configured_database(environment, tenant):
    opened = []
    environment.setenv("POSTGRES_URL", "postgresql://app@db.invalid/x")
    environment.setattr("psycopg.connect", lambda url, **_: opened.append(url) or pytest.fail("enough"))
    deps = built()
    ctx = make_ctx(tenant)

    for read in (lambda: deps.rows(ctx, "patients"), lambda: deps.run_sql(ctx, "SELECT 1")):
        with pytest.raises(pytest.fail.Exception):
            read()

    assert opened == ["postgresql://app@db.invalid/x"] * 2


def test_the_default_triples_are_those_of_the_repository():
    path = settings_module.Settings().TRIPLES_PATH

    assert path == Path("data/med_triples.parquet")
    assert (Path(__file__).resolve().parents[2] / path).exists()
