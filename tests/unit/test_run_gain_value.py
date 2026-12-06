import json
from pathlib import Path

import pytest

from eval.run_gain_value import OUT_NAME, gain_value, main, user_gains

REPO_ROOT = Path(__file__).resolve().parents[2]


def write_pair(folder: Path, vanilla: object, aegismed: object) -> Path:
    (folder / "ragas_vanilla.json").write_text(json.dumps(vanilla), encoding="utf-8")
    (folder / "ragas_aegismed.json").write_text(json.dumps(aegismed), encoding="utf-8")
    return folder


def test_relative_change_of_a_known_pair_is_exact(tmp_path):
    write_pair(tmp_path, {"faithfulness": 0.8}, {"faithfulness": 0.9})
    assert gain_value(tmp_path) == {"ragas_faithfulness_relative_change": (0.9 - 0.8) / 0.8}


def test_a_drop_gives_a_negative_change(tmp_path):
    write_pair(tmp_path, {"answer_relevancy": 0.5}, {"answer_relevancy": 0.25})
    assert gain_value(tmp_path) == {"ragas_answer_relevancy_relative_change": -0.5}


def test_a_zero_vanilla_is_omitted(tmp_path):
    write_pair(
        tmp_path,
        {"faithfulness": 0.0, "context_precision": 0.5},
        {"faithfulness": 0.9, "context_precision": 1},
    )
    assert gain_value(tmp_path) == {"ragas_context_precision_relative_change": 1.0}


def test_a_metric_in_only_one_file_is_omitted(tmp_path):
    write_pair(
        tmp_path, {"faithfulness": 0.5, "only_vanilla": 0.4}, {"faithfulness": 0.5, "only_aegismed": 0.7}
    )
    assert gain_value(tmp_path) == {"ragas_faithfulness_relative_change": 0.0}


@pytest.mark.parametrize("bad", ["0.9", None, True, [0.9], {"v": 0.9}])
def test_a_value_that_is_not_a_number_is_omitted_on_either_side(tmp_path, bad):
    write_pair(
        tmp_path,
        {"faithfulness": bad, "context_precision": 0.5},
        {"faithfulness": 0.9, "context_precision": 0.5},
    )
    assert gain_value(tmp_path) == {"ragas_context_precision_relative_change": 0.0}
    write_pair(
        tmp_path,
        {"faithfulness": 0.9, "context_precision": 0.5},
        {"faithfulness": bad, "context_precision": 0.5},
    )
    assert gain_value(tmp_path) == {"ragas_context_precision_relative_change": 0.0}


def test_non_ragas_keys_are_never_added(tmp_path):
    write_pair(tmp_path, {"faithfulness": 0.5}, {"faithfulness": 1.0})
    assert list(gain_value(tmp_path)) == ["ragas_faithfulness_relative_change"]


@pytest.mark.parametrize("missing", ["ragas_vanilla.json", "ragas_aegismed.json"])
def test_a_missing_ragas_file_raises(tmp_path, missing):
    write_pair(tmp_path, {"faithfulness": 0.5}, {"faithfulness": 0.5})
    (tmp_path / missing).unlink()
    with pytest.raises(OSError):
        gain_value(tmp_path)


@pytest.mark.parametrize("text", ["{not json", "[0.5]", "\xff"])
def test_an_unreadable_ragas_file_raises(tmp_path, text):
    write_pair(tmp_path, {"faithfulness": 0.5}, {"faithfulness": 0.5})
    (tmp_path / "ragas_vanilla.json").write_bytes(text.encode("latin-1"))
    with pytest.raises(ValueError):
        gain_value(tmp_path)


def test_main_writes_exactly_the_returned_dict(tmp_path):
    write_all(tmp_path)
    questions = tmp_path / "q.jsonl"
    assert main(["--results-dir", str(tmp_path), "--questions", str(questions)]) == 0
    written = json.loads((tmp_path / OUT_NAME).read_text(encoding="utf-8"))
    assert OUT_NAME == "gain_value.json"
    assert written == {**gain_value(tmp_path), "user_gains": user_gains(tmp_path, questions)}


def test_main_turns_a_missing_file_into_one_line_and_exit_1(tmp_path, capsys):
    assert main(["--results-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    lines = (captured.out + captured.err).strip().splitlines()
    assert len(lines) == 1 and "Traceback" not in lines[0]
    assert not (tmp_path / OUT_NAME).exists()


def test_only_the_three_ragas_scores_get_a_change(tmp_path):
    vanilla = {"faithfulness": 0.8, "answer_relevancy": 0.5, "context_precision": 0.25}
    aegismed = {"faithfulness": 0.9, "answer_relevancy": 0.25, "context_precision": 0.5}
    write_pair(
        tmp_path,
        {**vanilla, "other_clinic_passages": 4, "extra_score": 0.5},
        {**aegismed, "other_clinic_passages": 0, "extra_score": 1.0},
    )
    assert gain_value(tmp_path) == {
        "ragas_faithfulness_relative_change": (0.9 - 0.8) / 0.8,
        "ragas_answer_relevancy_relative_change": -0.5,
        "ragas_context_precision_relative_change": 1.0,
    }


def test_the_leak_count_alone_gives_no_change(tmp_path):
    write_pair(tmp_path, {"other_clinic_passages": 4}, {"other_clinic_passages": 0})
    assert gain_value(tmp_path) == {}


def test_the_metrics_are_run_ragas_metrics():
    from eval import run_gain_value, run_ragas

    assert run_gain_value.METRICS is run_ragas.METRICS


def method(mean_ms: float, correct: int, total: int = 10, images: int = 2) -> dict:
    return {
        "latency_ms": {"mean": mean_ms},
        "fields_correct": correct,
        "fields_total": total,
        "n_images": images,
    }


def write_all(folder: Path, **override: object) -> Path:
    """All five result files with small known numbers; the questions file is folder / q.jsonl."""
    write_pair(
        folder,
        {"faithfulness": 0.8, "other_clinic_passages": 4},
        {"faithfulness": 0.9, "other_clinic_passages": 0},
    )
    files = {
        "vision_accuracy.json": {
            "methods": {"VLM_NIM": method(1000.0, 8), "OCR_LLM": method(250.0, 9)},
        },
        "atlaskv_cloud.json": {
            "n_questions": 20,
            "summary": {
                "full": {"sent_chars": {"mean": 800.0}, "latency_ms": {"mean": 2000.0}},
                "pruned": {"sent_chars": {"mean": 200.0}, "latency_ms": {"mean": 500.0}},
            },
        },
        "sql_accuracy.json": {"execution_accuracy": 1.0, "questions": 20},
        **override,
    }
    for name, data in files.items():
        (folder / name).write_text(json.dumps(data), encoding="utf-8")
    (folder / "q.jsonl").write_text('{"q": 1}\n\n{"q": 2}\n   \n{"q": 3}\n', encoding="utf-8")
    return folder


def gains(folder: Path) -> dict:
    return user_gains(folder, folder / "q.jsonl")


def test_other_clinic_passages_entry(tmp_path):
    write_all(tmp_path)
    assert gains(tmp_path)["other_clinic_passages"] == {
        "questions": 3,
        "vanilla": 4,
        "aegismed": 0,
        "removed": 4,
        "removed_fraction": 1.0,
        "formula": gains(tmp_path)["other_clinic_passages"]["formula"],
        "sources": ["ragas_vanilla.json", "ragas_aegismed.json", "q.jsonl"],
    }


def test_removed_fraction_uses_vanilla_as_denominator(tmp_path):
    write_all(tmp_path)
    write_pair(tmp_path, {"other_clinic_passages": 8}, {"other_clinic_passages": 2})
    entry = gains(tmp_path)["other_clinic_passages"]
    assert (entry["removed"], entry["removed_fraction"]) == (6, 0.75)


def test_lab_report_reading_time_entry(tmp_path):
    write_all(tmp_path)
    entry = gains(tmp_path)["lab_report_reading_time"]
    assert {k: v for k, v in entry.items() if k != "formula"} == {
        "reports": 2,
        "vlm_nim_mean_ms": 1000.0,
        "ocr_llm_mean_ms": 250.0,
        "saved_ms": 750.0,
        "saved_s": 0.75,
        "saved_fraction": 0.75,
        "vlm_nim_fields_correct": 8,
        "ocr_llm_fields_correct": 9,
        "fields_total": 10,
        "sources": ["vision_accuracy.json"],
    }


def test_fields_read_per_report_entry(tmp_path):
    write_all(tmp_path)
    entry = gains(tmp_path)["fields_read_per_report"]
    assert {k: v for k, v in entry.items() if k != "formula"} == {
        "fields_correct": 9,
        "reports": 2,
        "per_report": 4.5,
        "sources": ["vision_accuracy.json"],
    }


def test_kg_context_entry(tmp_path):
    write_all(tmp_path)
    entry = gains(tmp_path)["kg_context"]
    assert {k: v for k, v in entry.items() if k != "formula"} == {
        "questions": 20,
        "full_sent_chars_mean": 800.0,
        "pruned_sent_chars_mean": 200.0,
        "chars_saved": 600.0,
        "chars_saved_fraction": 0.75,
        "full_latency_ms_mean": 2000.0,
        "pruned_latency_ms_mean": 500.0,
        "latency_saved_ms": 1500.0,
        "latency_saved_fraction": 0.75,
        "sources": ["atlaskv_cloud.json"],
    }


def test_sql_entry(tmp_path):
    write_all(tmp_path)
    entry = gains(tmp_path)["sql_without_writing_sql"]
    assert {k: v for k, v in entry.items() if k != "formula"} == {
        "questions": 20,
        "execution_accuracy": 1.0,
        "answered_correctly": 20,
        "sources": ["sql_accuracy.json"],
    }


def test_exactly_five_entries(tmp_path):
    write_all(tmp_path)
    assert list(gains(tmp_path)) == [
        "other_clinic_passages",
        "lab_report_reading_time",
        "fields_read_per_report",
        "kg_context",
        "sql_without_writing_sql",
    ]


def test_no_formula_or_source_holds_a_digit(tmp_path):
    write_all(tmp_path)
    for entry in gains(tmp_path).values():
        assert entry["formula"] and not any(c.isdigit() for c in entry["formula"])
        assert not any(c.isdigit() for source in entry["sources"] for c in source)


def test_unequal_fields_total_raises(tmp_path):
    write_all(
        tmp_path,
        **{
            "vision_accuracy.json": {
                "methods": {"VLM_NIM": method(1000.0, 8, total=11), "OCR_LLM": method(250.0, 9)}
            }
        },
    )
    with pytest.raises(ValueError, match="fields_total"):
        gains(tmp_path)


def test_unequal_n_images_raises(tmp_path):
    write_all(
        tmp_path,
        **{
            "vision_accuracy.json": {
                "methods": {"VLM_NIM": method(1000.0, 8, images=3), "OCR_LLM": method(250.0, 9)}
            }
        },
    )
    with pytest.raises(ValueError, match="n_images"):
        gains(tmp_path)


def test_missing_key_names_file_and_dotted_key(tmp_path):
    write_all(tmp_path, **{"sql_accuracy.json": {"questions": 20}})
    with pytest.raises(ValueError, match=r"sql_accuracy\.json.*execution_accuracy"):
        gains(tmp_path)


@pytest.mark.parametrize("bad", [True, 1.5, -1, "4", None])
def test_a_leak_count_that_is_not_a_count_raises(tmp_path, bad):
    write_all(tmp_path)
    write_pair(tmp_path, {"other_clinic_passages": bad}, {"other_clinic_passages": 0})
    with pytest.raises(ValueError, match=r"ragas_vanilla\.json.*other_clinic_passages"):
        gains(tmp_path)


@pytest.mark.parametrize("bad", [True, "1", None, float("nan"), float("inf")])
def test_a_non_finite_or_non_number_raises(tmp_path, bad):
    write_all(tmp_path, **{"sql_accuracy.json": {"execution_accuracy": bad, "questions": 20}})
    with pytest.raises(ValueError, match="execution_accuracy"):
        gains(tmp_path)


@pytest.mark.parametrize("bad", [1.5, -0.1])
def test_execution_accuracy_outside_0_1_raises(tmp_path, bad):
    write_all(tmp_path, **{"sql_accuracy.json": {"execution_accuracy": bad, "questions": 20}})
    with pytest.raises(ValueError, match="execution_accuracy"):
        gains(tmp_path)


@pytest.mark.parametrize("bad", [0, -3, True, 2.5])
def test_sql_questions_must_be_positive_int(tmp_path, bad):
    write_all(tmp_path, **{"sql_accuracy.json": {"execution_accuracy": 1.0, "questions": bad}})
    with pytest.raises(ValueError, match="questions"):
        gains(tmp_path)


def test_zero_vanilla_leak_count_gives_a_null_fraction(tmp_path):
    write_all(tmp_path)
    write_pair(tmp_path, {"other_clinic_passages": 0}, {"other_clinic_passages": 0})
    entry = gains(tmp_path)["other_clinic_passages"]
    assert (entry["removed"], entry["removed_fraction"]) == (0, None)


def test_zero_vlm_latency_gives_a_null_saved_fraction_only(tmp_path):
    write_all(
        tmp_path,
        **{"vision_accuracy.json": {"methods": {"VLM_NIM": method(0.0, 8), "OCR_LLM": method(250.0, 9)}}},
    )
    entry = gains(tmp_path)["lab_report_reading_time"]
    assert (entry["saved_ms"], entry["saved_s"], entry["saved_fraction"]) == (-250.0, -0.25, None)


def test_zero_full_chars_and_latency_give_null_fractions(tmp_path):
    full = {"sent_chars": {"mean": 0.0}, "latency_ms": {"mean": 0.0}}
    pruned = {"sent_chars": {"mean": 0.0}, "latency_ms": {"mean": 500.0}}
    write_all(
        tmp_path,
        **{"atlaskv_cloud.json": {"n_questions": 20, "summary": {"full": full, "pruned": pruned}}},
    )
    entry = gains(tmp_path)["kg_context"]
    assert (entry["chars_saved"], entry["chars_saved_fraction"]) == (0.0, None)
    assert (entry["latency_saved_ms"], entry["latency_saved_fraction"]) == (-500.0, None)


def test_zero_reports_give_a_null_per_report(tmp_path):
    write_all(
        tmp_path,
        **{
            "vision_accuracy.json": {
                "methods": {"VLM_NIM": method(1000.0, 0, images=0), "OCR_LLM": method(250.0, 0, images=0)}
            }
        },
    )
    entry = gains(tmp_path)["fields_read_per_report"]
    assert (entry["reports"], entry["per_report"]) == (0, None)


@pytest.mark.parametrize("null_method", ["VLM_NIM", "OCR_LLM"])
def test_a_null_vision_mean_nulls_every_derived_value(tmp_path, null_method):
    methods = {"VLM_NIM": method(1000.0, 8), "OCR_LLM": method(250.0, 9)}
    methods[null_method] = method(None, 8)
    write_all(tmp_path, **{"vision_accuracy.json": {"methods": methods}})
    entry = gains(tmp_path)["lab_report_reading_time"]
    assert (entry["saved_ms"], entry["saved_s"], entry["saved_fraction"]) == (None, None, None)
    assert entry["reports"] == 2


def test_a_null_full_kg_mean_nulls_only_what_derives_from_it(tmp_path):
    full = {"sent_chars": {"mean": None}, "latency_ms": {"mean": 2000.0}}
    pruned = {"sent_chars": {"mean": 200.0}, "latency_ms": {"mean": 500.0}}
    write_all(
        tmp_path,
        **{"atlaskv_cloud.json": {"n_questions": 20, "summary": {"full": full, "pruned": pruned}}},
    )
    entry = gains(tmp_path)["kg_context"]
    assert (entry["full_sent_chars_mean"], entry["chars_saved"], entry["chars_saved_fraction"]) == (
        None,
        None,
        None,
    )
    assert entry["latency_saved_fraction"] == 0.75


def test_a_null_pruned_kg_latency_nulls_the_latency_values(tmp_path):
    full = {"sent_chars": {"mean": 800.0}, "latency_ms": {"mean": 2000.0}}
    pruned = {"sent_chars": {"mean": 200.0}, "latency_ms": {"mean": None}}
    write_all(
        tmp_path,
        **{"atlaskv_cloud.json": {"n_questions": 20, "summary": {"full": full, "pruned": pruned}}},
    )
    entry = gains(tmp_path)["kg_context"]
    assert (entry["latency_saved_ms"], entry["latency_saved_fraction"]) == (None, None)
    assert entry["chars_saved_fraction"] == 0.75


def test_a_missing_mean_key_still_raises(tmp_path):
    write_all(
        tmp_path,
        **{"vision_accuracy.json": {"methods": {"VLM_NIM": method(1000.0, 8), "OCR_LLM": method(250.0, 9)}}},
    )
    vision = json.loads((tmp_path / "vision_accuracy.json").read_text(encoding="utf-8"))
    del vision["methods"]["VLM_NIM"]["latency_ms"]["mean"]
    (tmp_path / "vision_accuracy.json").write_text(json.dumps(vision), encoding="utf-8")
    with pytest.raises(ValueError, match=r"vision_accuracy\.json.*VLM_NIM\.latency_ms\.mean"):
        gains(tmp_path)


@pytest.mark.parametrize("bad", [True, "5", float("nan"), float("inf")])
def test_a_bad_non_null_mean_still_raises(tmp_path, bad):
    write_all(
        tmp_path,
        **{"vision_accuracy.json": {"methods": {"VLM_NIM": method(bad, 8), "OCR_LLM": method(250.0, 9)}}},
    )
    with pytest.raises(ValueError, match="latency_ms.mean"):
        gains(tmp_path)


def test_main_prints_the_value_error_message(tmp_path, capsys):
    write_all(tmp_path, **{"sql_accuracy.json": {"questions": 20}})
    code = main(["--results-dir", str(tmp_path), "--questions", str(tmp_path / "q.jsonl")])
    err = capsys.readouterr().err
    assert code == 1
    prefix = f"Could not compute the gain from {tmp_path.as_posix()}: "
    assert err.strip().splitlines() == [prefix + "sql_accuracy.json: execution_accuracy is missing."]
    assert not (tmp_path / OUT_NAME).exists()


def test_main_prints_only_the_type_name_for_an_oserror(tmp_path, capsys):
    write_all(tmp_path)
    (tmp_path / "vision_accuracy.json").unlink()
    main(["--results-dir", str(tmp_path), "--questions", str(tmp_path / "q.jsonl")])
    err = capsys.readouterr().err
    assert err.strip().endswith(": FileNotFoundError.")


def test_main_writes_null_for_a_null_mean(tmp_path):
    methods = {"VLM_NIM": method(None, 8), "OCR_LLM": method(250.0, 9)}
    write_all(tmp_path, **{"vision_accuracy.json": {"methods": methods}})
    assert main(["--results-dir", str(tmp_path), "--questions", str(tmp_path / "q.jsonl")]) == 0
    written = json.loads((tmp_path / OUT_NAME).read_text(encoding="utf-8"))
    assert written["user_gains"]["lab_report_reading_time"]["saved_fraction"] is None


def test_a_file_that_is_not_an_object_raises(tmp_path):
    write_all(tmp_path, **{"atlaskv_cloud.json": [1]})
    with pytest.raises(ValueError, match="atlaskv_cloud.json"):
        gains(tmp_path)


def test_a_missing_questions_file_raises_oserror(tmp_path):
    write_all(tmp_path)
    with pytest.raises(OSError):
        user_gains(tmp_path, tmp_path / "absent.jsonl")


@pytest.mark.parametrize("line", ["{bad", "[1]", "3"])
def test_a_bad_question_line_raises(tmp_path, line):
    write_all(tmp_path)
    (tmp_path / "q.jsonl").write_text('{"q": 1}\n' + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="q.jsonl"):
        gains(tmp_path)


def test_main_reports_a_missing_vision_file_and_writes_nothing(tmp_path, capsys):
    write_all(tmp_path)
    (tmp_path / "vision_accuracy.json").unlink()
    code = main(["--results-dir", str(tmp_path), "--questions", str(tmp_path / "q.jsonl")])
    captured = capsys.readouterr()
    assert code == 1
    assert len((captured.out + captured.err).strip().splitlines()) == 1
    assert not (tmp_path / OUT_NAME).exists()


def test_main_prints_one_summary_line(tmp_path, capsys):
    write_all(tmp_path)
    main(["--results-dir", str(tmp_path), "--questions", str(tmp_path / "q.jsonl")])
    assert capsys.readouterr().out.startswith("1 relative changes and 5 user gains -> ")


def test_committed_gain_value_is_fresh(tmp_path):
    results = REPO_ROOT / "eval" / "results"
    questions = REPO_ROOT / "eval" / "data" / "rag_questions.jsonl"
    expected = {**gain_value(results), "user_gains": user_gains(results, questions)}
    assert json.loads((results / OUT_NAME).read_text(encoding="utf-8")) == expected
