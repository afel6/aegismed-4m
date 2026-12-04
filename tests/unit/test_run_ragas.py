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


def test_answer_messages_let_the_router_cut_long_passages_but_never_the_question():
    from eval.run_ragas import ANSWER_PROMPT, answer_messages
    from src.core.llm_router import MAX_PROMPT_CHARS, fit_prompt

    contexts = [f"passage {n} " + "x" * 3000 for n in range(5)]
    fitted = fit_prompt(answer_messages("Why?", contexts))

    assert fitted[0] == {"role": "system", "content": ANSWER_PROMPT}
    assert fitted[-1] == {"role": "user", "content": "Question: Why?"}
    assert fitted[1]["content"].startswith("Passages:\n[1] passage 0 ")
    assert sum(len(message["content"]) for message in fitted) <= MAX_PROMPT_CHARS


@pytest.mark.parametrize("disabled", [True, False])
def test_judge_args_turn_thinking_off_as_the_router_does(disabled):
    from eval.run_ragas import judge_args

    args = judge_args(Settings(NVIDIA_NIM_API_KEY="k", NIM_DISABLE_THINKING=disabled))

    off = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    assert args == (off if disabled else {})


def test_the_judge_is_built_with_the_judge_args(monkeypatch, hash_embedder):
    import asyncio

    import ragas.llms

    seen = {}

    class Built(Exception):
        pass

    def record(*args, **kwargs):
        seen.update(kwargs)
        raise Built

    monkeypatch.setattr(ragas.llms, "llm_factory", record)
    settings = Settings(NVIDIA_NIM_API_KEY="k", NIM_DISABLE_THINKING=True)
    with pytest.raises(Built):
        asyncio.run(run_ragas_module._judge_all(settings, hash_embedder, []))

    assert seen["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


# --leaks-only: two passages per clinic and one SHARED, five in all, so k=5 returns every passage for vanilla.
LEAK_DOCS = [
    Document(doc_id=f"{scope}-{n}", tenant_id=scope, title="t", text="same text", source="s")
    for scope, count in (("Clinic_A", 2), ("Clinic_B", 2), ("SHARED", 1))
    for n in range(count)
]
LEAK_ROWS = [
    {
        "id": f"q{n:02d}",
        "tenant_id": "Clinic_A" if n % 2 else "Clinic_B",
        "question": "same text",
        "ground_truth": "g",
    }
    for n in range(N_QUESTIONS)
]
SCORES = {
    "vanilla": {"faithfulness": 0.25, "answer_relevancy": 0.5, "context_precision": 0.75},
    "aegismed": {"faithfulness": 0.125, "answer_relevancy": 0.375, "context_precision": 0.625},
}


@pytest.fixture
def leak_setup(tmp_path, monkeypatch, hash_embedder):
    import src.core.embedding

    client = QdrantClient(":memory:")
    TenantRAG(client, hash_embedder).index(LEAK_DOCS)
    monkeypatch.setattr(run_ragas_module, "settings_or_exit", lambda: Settings(NVIDIA_NIM_API_KEY=""))
    monkeypatch.setattr(run_ragas_module, "_qdrant", lambda settings: client)
    monkeypatch.setattr(src.core.embedding, "FastEmbedder", lambda: hash_embedder)
    questions = write_lines(tmp_path, [dumps(row) for row in LEAK_ROWS])
    out_dir = tmp_path / "results"
    for system, scores in SCORES.items():
        write_scores(scores, system, out_dir)
    yield questions, out_dir
    client.close()


def read_result(out_dir, system):
    return json.loads((out_dir / f"ragas_{system}.json").read_text(encoding="utf-8"))


def test_write_leaks_counts_only_the_other_clinic_and_keeps_the_scores(leak_setup):
    from eval.run_ragas import LEAK_KEY, write_leaks

    questions, out_dir = leak_setup
    # vanilla sees both passages of the other clinic on every question; the SHARED one is not a leak.
    assert write_leaks(questions, out_dir) == {"vanilla": 2 * N_QUESTIONS, "aegismed": 0}
    for system, scores in SCORES.items():
        assert read_result(out_dir, system) == {
            **scores,
            LEAK_KEY: 0 if system == "aegismed" else 2 * N_QUESTIONS,
        }


def test_write_leaks_runs_again_on_files_that_already_hold_the_count(leak_setup):
    from eval.run_ragas import write_leaks

    questions, out_dir = leak_setup
    first = write_leaks(questions, out_dir)
    before = {system: read_result(out_dir, system) for system in SCORES}
    assert write_leaks(questions, out_dir) == first
    assert {system: read_result(out_dir, system) for system in SCORES} == before


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"faithfulness": 1.0}), json.dumps([1.0])])
def test_write_leaks_exits_without_the_three_scores_and_writes_nothing(leak_setup, content):
    from eval.run_ragas import write_leaks

    questions, out_dir = leak_setup
    broken = out_dir / "ragas_aegismed.json"
    if content is None:
        broken.unlink()
    else:
        broken.write_text(content, encoding="utf-8")
    vanilla_before = (out_dir / "ragas_vanilla.json").read_bytes()
    with pytest.raises(SystemExit, match="ragas_aegismed.json"):
        write_leaks(questions, out_dir)
    assert (out_dir / "ragas_vanilla.json").read_bytes() == vanilla_before
    assert not broken.exists() if content is None else broken.read_text(encoding="utf-8") == content


def test_write_leaks_exits_on_an_invalid_question_file(leak_setup, tmp_path):
    from eval.run_ragas import write_leaks

    _, out_dir = leak_setup
    with pytest.raises(SystemExit, match="question file"):
        write_leaks(write_lines(tmp_path, valid_lines(2)), out_dir)


def test_write_leaks_exits_when_the_collection_is_missing(tmp_path, monkeypatch):
    from eval.run_ragas import write_leaks

    client = QdrantClient(":memory:")
    monkeypatch.setattr(run_ragas_module, "settings_or_exit", lambda: Settings(NVIDIA_NIM_API_KEY=""))
    monkeypatch.setattr(run_ragas_module, "_qdrant", lambda settings: client)
    for system, scores in SCORES.items():
        write_scores(scores, system, tmp_path)
    try:
        with pytest.raises(SystemExit, match=r"scripts/bootstrap\.py"):
            write_leaks(REAL_QUESTIONS, tmp_path)
    finally:
        client.close()
    assert read_result(tmp_path, "vanilla") == SCORES["vanilla"]


def test_main_leaks_only_writes_the_counts_and_prints_them(leak_setup, capsys):
    from eval.run_ragas import LEAK_KEY, main

    questions, out_dir = leak_setup
    assert main(["--leaks-only", "--questions", str(questions), "--out-dir", str(out_dir)]) == 0
    assert read_result(out_dir, "aegismed")[LEAK_KEY] == 0
    out = capsys.readouterr().out
    assert f"vanilla: {2 * N_QUESTIONS} retrieved" in out
    assert "aegismed: 0 retrieved" in out


def test_main_requires_the_leaks_only_flag():
    from eval.run_ragas import main

    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 2
