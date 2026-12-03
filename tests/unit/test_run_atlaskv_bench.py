import json
import re
import sys
from pathlib import Path

import pytest

from eval import run_atlaskv_bench
from eval.run_atlaskv_bench import atlaskv_bench, load_questions, main
from src.atlaskv.context import KnowledgeContext
from src.core.llm_router import MAX_PROMPT_CHARS
from src.core.schemas import Triple
from src.core.testing import FakeLLM, make_ctx
from src.pipeline.prompt import answer_messages

REPO = Path(__file__).resolve().parents[2]
N_EFFECTS = 20
PRUNED_TRIPLES = 12
RUN = {"git_commit": "abc123", "git_dirty": False, "timestamp_utc": "2026-01-01T00:00:00Z"}
MODEL = "test-model"


def triple(subject, predicate, obj):
    return Triple(subject=subject, predicate=predicate, object=obj, tenant_scope="SHARED", source="test-src")


EFFECTS = [triple("Aspirin", "causes_side_effect", f"Effect{i:02d}") for i in range(N_EFFECTS)]
# Within 2 hops of Aspirin: 20 side effects, the indication and one symptom of the first effect.
TRIPLES = [
    *EFFECTS,
    triple("Aspirin", "treats", "Migraine"),
    triple("Effect00", "presents_symptom", "Rash"),
    triple("Warfarin", "treats", "Thrombosis"),
]
WITHIN_2_HOPS = N_EFFECTS + 2
QUESTIONS = [
    {"id": "q1", "tenant_id": "Clinic_A", "question": "What are the side effects of Aspirin?"},
    {"id": "q2", "tenant_id": "Clinic_B", "question": "Is Aspirin safe for migraine?"},
]
BUILD = (0.0, 0.5)
Q1_PRUNED = (0.0, 0.1)
Q1_FULL = (0.0, 0.3)
Q2_PRUNED = (0.0, 0.5)
Q2_FULL = (0.0, 1.0)
CLOCK_PAIRS = [BUILD, Q1_PRUNED, Q1_FULL, Q2_PRUNED, Q2_FULL]


def clock_of(*pairs):
    return iter([value for pair in pairs for value in pair]).__next__


def run_bench(tmp_path, replies=("r1", "r22", "r3", "r4444"), pairs=CLOCK_PAIRS, llm=None):
    llm = llm or FakeLLM(list(replies))
    out = tmp_path / "out" / "bench.json"
    result = atlaskv_bench(TRIPLES, QUESTIONS, llm, out, RUN, MODEL, clock=clock_of(*pairs))
    return result, llm, out


def expected_text(question, tenant, top_k):
    ctx = make_ctx(tenant, "CLOUD_NIM")
    return KnowledgeContext(TRIPLES).for_question(ctx, question, None, hops=2, top_k=top_k)[1]


def test_build_ms_comes_from_the_clock(tmp_path):
    assert run_bench(tmp_path)[0]["build_ms"] == 500.0


def test_pruned_has_top_k_triples_and_full_has_every_triple_within_two_hops(tmp_path):
    for entry in run_bench(tmp_path)[0]["questions"]:
        assert entry["pruned"]["triples"] == PRUNED_TRIPLES
        assert entry["full"]["triples"] == WITHIN_2_HOPS
    assert WITHIN_2_HOPS > PRUNED_TRIPLES


def test_chars_are_the_length_of_the_knowledge_text_of_each_variant(tmp_path):
    for entry, q in zip(run_bench(tmp_path)[0]["questions"], QUESTIONS, strict=True):
        pruned = expected_text(q["question"], q["tenant_id"], PRUNED_TRIPLES)
        full = expected_text(q["question"], q["tenant_id"], len(TRIPLES))
        assert entry["pruned"]["chars"] == len(pruned)
        assert entry["full"]["chars"] == len(full)
        assert len(full) > len(pruned)


def test_sent_chars_sum_the_message_contents_of_the_prompt(tmp_path):
    for entry, q in zip(run_bench(tmp_path)[0]["questions"], QUESTIONS, strict=True):
        for variant, top_k in (("pruned", PRUNED_TRIPLES), ("full", len(TRIPLES))):
            text = expected_text(q["question"], q["tenant_id"], top_k)
            messages = answer_messages(q["question"], knowledge=text)
            assert entry[variant]["sent_chars"] == sum(len(m["content"]) for m in messages)


def test_llm_gets_the_pruned_text_first_and_the_full_text_second(tmp_path):
    _, llm, _ = run_bench(tmp_path)
    q = QUESTIONS[0]
    for call, top_k in zip(llm.calls[:2], (PRUNED_TRIPLES, len(TRIPLES)), strict=True):
        text = expected_text(q["question"], q["tenant_id"], top_k)
        assert call["messages"] == answer_messages(q["question"], knowledge=text)
    assert len(llm.calls) == 4


def test_latency_is_the_clock_pair_of_each_call(tmp_path):
    first = run_bench(tmp_path)[0]["questions"][0]
    assert first["pruned"]["latency_ms"] == 100.0
    assert first["full"]["latency_ms"] == 300.0


def test_reply_chars_is_the_length_of_the_reply(tmp_path):
    questions = run_bench(tmp_path)[0]["questions"]
    assert [q["pruned"]["reply_chars"] for q in questions] == [2, 2]
    assert [q["full"]["reply_chars"] for q in questions] == [3, 5]
    assert "error" not in questions[0]["pruned"]


def test_question_entries_carry_id_and_tenant(tmp_path):
    questions = run_bench(tmp_path)[0]["questions"]
    assert [(q["id"], q["tenant_id"]) for q in questions] == [("q1", "Clinic_A"), ("q2", "Clinic_B")]


def test_failing_chat_records_error_and_latency_and_the_run_goes_on(tmp_path):
    result, llm, _ = run_bench(tmp_path, replies=("r1", "r2", "r3"))
    failed = result["questions"][1]["full"]
    assert failed["error"] == "LLMUnavailableError"
    assert failed["latency_ms"] == 1000.0
    assert "reply_chars" not in failed
    assert len(llm.calls) == 4
    assert result["summary"]["full"]["n_failed"] == 1
    assert result["summary"]["pruned"]["n_failed"] == 0


def test_latency_summary_covers_successful_calls_only(tmp_path):
    summary = run_bench(tmp_path, replies=("r1", "r2", "r3"))[0]["summary"]
    assert summary["full"]["latency_ms"] == {"n": 1, "mean": 300.0, "median": 300.0}
    assert summary["pruned"]["latency_ms"]["n"] == 2
    assert summary["pruned"]["latency_ms"]["mean"] == 300.0
    assert summary["pruned"]["latency_ms"]["median"] == 300.0


def test_size_summaries_are_over_all_questions(tmp_path):
    summary = run_bench(tmp_path)[0]["summary"]
    assert summary["pruned"]["triples"] == {"mean": 12, "median": 12}
    assert summary["full"]["triples"] == {"mean": WITHIN_2_HOPS, "median": WITHIN_2_HOPS}
    chars = [e["full"]["chars"] for e in run_bench(tmp_path)[0]["questions"]]
    assert summary["full"]["chars"]["mean"] == sum(chars) / 2
    assert set(summary["pruned"]["sent_chars"]) == {"mean", "median"}


def test_each_call_carries_the_tenant_and_cloud_mode(tmp_path):
    _, llm, _ = run_bench(tmp_path)
    assert [c["ctx"].tenant_id for c in llm.calls] == ["Clinic_A", "Clinic_A", "Clinic_B", "Clinic_B"]
    assert {c["ctx"].mode for c in llm.calls} == {"CLOUD_NIM"}


def test_output_file_equals_the_returned_dict(tmp_path):
    result, _, out = run_bench(tmp_path)
    text = out.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert json.loads(text) == result


def test_output_states_what_was_and_was_not_measured(tmp_path):
    result, _, out = run_bench(tmp_path)
    assert result["benchmark"] == "atlaskv_bench"
    assert result["vram_measured"] is False
    assert result["kaggle_kv_cache_experiment"] == "dropped"
    assert "AtlasKV-inspired" in result["name"]
    assert result["mode"] == "CLOUD_NIM"
    assert result["model"] == MODEL
    assert re.search(r"AtlasKV(?!-inspired|-lite)", out.read_text(encoding="utf-8")) is None


def test_output_records_the_setup(tmp_path):
    result = run_bench(tmp_path)[0]
    assert result["max_prompt_chars"] == MAX_PROMPT_CHARS
    assert (result["hops"], result["top_k"]) == (2, 12)
    assert result["n_questions"] == len(QUESTIONS)
    assert result["n_triples"] == len(TRIPLES)
    assert result["run"] == RUN


def test_empty_question_list_writes_a_summary_with_no_values(tmp_path):
    out = tmp_path / "bench.json"
    atlaskv_bench(TRIPLES, [], FakeLLM([]), out, RUN, MODEL, clock=clock_of(BUILD))
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["questions"] == []
    for variant in ("pruned", "full"):
        assert data["summary"][variant]["triples"] == {"mean": None, "median": None}
        assert data["summary"][variant]["latency_ms"]["n"] == 0


def line(**fields):
    return json.dumps({"id": "k1", "tenant_id": "Clinic_A", "question": "Why?", **fields})


def write_lines(tmp_path, *lines):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_questions_reads_one_object_per_line_and_skips_blank_lines(tmp_path):
    path = write_lines(tmp_path, line(), "", line(id="k2", tenant_id="Clinic_B"))
    assert [q["id"] for q in load_questions(path)] == ["k1", "k2"]


@pytest.mark.parametrize(
    "bad",
    [
        "{not json",
        json.dumps({"id": "k1", "tenant_id": "Clinic_A"}),
        line(tenant_id="clinic_b"),
        line(question=""),
        line(id=5),
    ],
    ids=["bad-json", "missing-question", "unknown-tenant", "empty-question", "id-not-text"],
)
def test_load_questions_rejects_bad_lines(tmp_path, bad):
    with pytest.raises(ValueError):
        load_questions(write_lines(tmp_path, line(), bad))


def test_committed_questions_are_twenty_with_unique_ids():
    questions = load_questions(REPO / "eval" / "data" / "atlaskv_questions.jsonl")
    assert len(questions) == 20
    assert len({q["id"] for q in questions}) == 20


def test_main_missing_questions_exits_1_with_one_line_before_settings(tmp_path, monkeypatch, capsys):
    def never(*args, **kwargs):
        raise AssertionError("settings or network used before the questions were read")

    monkeypatch.setattr(run_atlaskv_bench, "settings_or_exit", never)
    monkeypatch.setattr(run_atlaskv_bench, "cloud_llm", never)
    out = tmp_path / "bench.json"
    argv = ["run_atlaskv_bench", "--questions", str(tmp_path / "missing.jsonl"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
    assert not out.exists()
