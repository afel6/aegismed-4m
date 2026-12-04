import json
from pathlib import Path

import pytest

from eval.run_gain_value import OUT_NAME, gain_value, main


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
    write_pair(
        tmp_path,
        {"faithfulness": 0.8, "context_precision": 0.0},
        {"faithfulness": 0.9, "context_precision": 1},
    )
    assert main(["--results-dir", str(tmp_path)]) == 0
    written = json.loads((tmp_path / OUT_NAME).read_text(encoding="utf-8"))
    assert OUT_NAME == "gain_value.json"
    assert written == gain_value(tmp_path)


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
