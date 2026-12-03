import json
import math
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

import eval.run_ragas as run_ragas_module
from eval.baselines.vanilla_rag import vanilla_search
from eval.run_ragas import N_QUESTIONS, load_questions, mean_scores, run_ragas, write_scores
from src.core.schemas import Document
from src.core.settings import Settings
from src.rag.tenant_rag import DEFAULT_COLLECTION, TenantRAG

REAL_QUESTIONS = Path(__file__).resolve().parents[2] / "eval" / "data" / "rag_questions.jsonl"
FIRST = {"id": "q01", "tenant_id": "Clinic_A", "question": "Why?", "ground_truth": "Because."}
SECOND = {"id": "q02", "tenant_id": "Clinic_B", "question": "How?", "ground_truth": "Like so."}
GOOD_SCORES = {"faithfulness": 1.0, "answer_relevancy": 1.0, "context_precision": 1.0}


def write_lines(tmp_path, lines):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def dumps(row):
    return json.dumps(row)


def valid_rows(count=N_QUESTIONS):
    return [{**FIRST, "id": f"q{n:02d}"} for n in range(count)]


def valid_lines(count=N_QUESTIONS):
    return [dumps(row) for row in valid_rows(count)]


def test_load_questions_returns_rows_in_order(tmp_path):
    path = write_lines(tmp_path, valid_lines())
    assert load_questions(path) == valid_rows()


@pytest.mark.parametrize(
    "bad_line",
    [
        "not json",
        dumps({**FIRST, "id": "bad", "extra": "x"}),
        dumps({k: v for k, v in FIRST.items() if k != "ground_truth"}),
        dumps({**FIRST, "id": "bad", "question": "  "}),
        dumps({**FIRST, "id": "bad", "ground_truth": " "}),
        dumps({**FIRST, "id": 1}),
        dumps({**FIRST, "id": "bad", "tenant_id": "SHARED"}),
        dumps([FIRST]),
    ],
)
def test_load_questions_rejects_a_bad_line(tmp_path, bad_line):
    lines = valid_lines()
    lines[1] = bad_line
    path = write_lines(tmp_path, lines)
    with pytest.raises(ValueError, match="line 2"):
        load_questions(path)


def test_load_questions_rejects_a_repeated_id(tmp_path):
    lines = valid_lines()
    lines[1] = dumps({**SECOND, "id": valid_rows()[0]["id"]})
    path = write_lines(tmp_path, lines)
    with pytest.raises(ValueError, match="repeats"):
        load_questions(path)


@pytest.mark.parametrize("count", [0, N_QUESTIONS - 1, N_QUESTIONS + 1])
def test_load_questions_requires_exactly_the_question_count(tmp_path, count):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(valid_lines(count)), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly"):
        load_questions(path)


def test_load_questions_accepts_the_shipped_question_set():
    assert len(load_questions(REAL_QUESTIONS)) == N_QUESTIONS


def test_mean_scores_averages_each_metric():
    rows = [
        {"faithfulness": 0.5, "answer_relevancy": 0.0, "context_precision": 1.0},
        {"faithfulness": 1.0, "answer_relevancy": 1.0, "context_precision": 0.5},
    ]
    assert mean_scores(rows) == {"faithfulness": 0.75, "answer_relevancy": 0.5, "context_precision": 0.75}


def test_mean_scores_returns_only_the_three_metrics():
    rows = [{**GOOD_SCORES, "noise": 5.0}]
    assert set(mean_scores(rows)) == set(GOOD_SCORES)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [GOOD_SCORES, {**GOOD_SCORES, "faithfulness": math.nan}],
        [{"faithfulness": 1.0, "answer_relevancy": 1.0}],
    ],
)
def test_mean_scores_rejects_unusable_input(rows):
    with pytest.raises(ValueError):
        mean_scores(rows)


def test_write_scores_creates_nested_dir_and_file(tmp_path):
    scores = {"faithfulness": 0.25, "answer_relevancy": 0.5, "context_precision": 0.75}
    path = write_scores(scores, "vanilla", tmp_path / "a" / "b")
    assert path == tmp_path / "a" / "b" / "ragas_vanilla.json"
    assert json.loads(path.read_text(encoding="utf-8")) == scores


def test_run_ragas_rejects_an_unknown_system_before_any_io(tmp_path):
    out_dir = tmp_path / "out"
    with pytest.raises(ValueError):
        run_ragas(tmp_path / "missing.jsonl", "other", out_dir)  # type: ignore[arg-type]
    assert not out_dir.exists()


def test_run_ragas_exits_without_a_nim_key(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ragas_module, "settings_or_exit", lambda: Settings(NVIDIA_NIM_API_KEY=""))
    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit, match="NVIDIA_NIM_API_KEY"):
        run_ragas(REAL_QUESTIONS, "vanilla", out_dir)
    assert not out_dir.exists()


def test_run_ragas_exits_when_the_collection_is_missing(tmp_path, monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(run_ragas_module, "settings_or_exit", lambda: Settings(NVIDIA_NIM_API_KEY="k"))
    monkeypatch.setattr(run_ragas_module, "_qdrant", lambda settings: client)
    out_dir = tmp_path / "out"
    try:
        with pytest.raises(SystemExit, match=r"scripts/bootstrap\.py"):
            run_ragas(REAL_QUESTIONS, "aegismed", out_dir)
    finally:
        client.close()
    assert not list(out_dir.glob("ragas_*.json"))


def test_run_ragas_exits_when_the_question_file_is_missing(tmp_path):
    with pytest.raises(SystemExit, match="could not be read"):
        run_ragas(tmp_path / "missing.jsonl", "vanilla", tmp_path / "out")


def test_run_ragas_exits_on_an_invalid_question_file(tmp_path):
    path = write_lines(tmp_path, valid_lines(2))
    with pytest.raises(SystemExit, match="not valid"):
        run_ragas(path, "vanilla", tmp_path / "out")


def test_run_ragas_exits_when_qdrant_does_not_answer(tmp_path, monkeypatch):
    class Down:
        def collection_exists(self, name):
            raise ResponseHandlingException(Exception("down"))

    monkeypatch.setattr(run_ragas_module, "settings_or_exit", lambda: Settings(NVIDIA_NIM_API_KEY="k"))
    monkeypatch.setattr(run_ragas_module, "_qdrant", lambda settings: Down())
    with pytest.raises(SystemExit, match="docker compose up -d qdrant"):
        run_ragas(REAL_QUESTIONS, "vanilla", tmp_path / "out")


def test_search_k_edges_and_empty_index(ctx_a, hash_embedder):
    client = QdrantClient(":memory:")
    try:
        rag = TenantRAG(client, hash_embedder)
        assert rag.index([]) == 0
        assert client.collection_exists(DEFAULT_COLLECTION) is False
        doc = Document(doc_id="d1", tenant_id="Clinic_A", title="t", text="some text", source="s")
        assert rag.index([doc]) == 1
        assert rag.search(ctx_a, "some text", k=0).passages == []
        assert vanilla_search(client, hash_embedder, "some text", k=0) == []
        with pytest.raises(ValueError):
            rag.search(ctx_a, "some text", k=-1)
        with pytest.raises(ValueError):
            vanilla_search(client, hash_embedder, "some text", k=-1)
    finally:
        client.close()
