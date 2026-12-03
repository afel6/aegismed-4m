import json
import sys
from datetime import date
from pathlib import Path

import pytest

from eval.run_vision_bench import load_truth, main, vision_bench
from src.core.errors import VisionParseError
from src.core.schemas import Biomarker, LabExtractionResult
from src.core.testing import FakeLLM

HEMO = {"name": "Hemoglobin", "value": 13.5, "unit": "g/dL"}
GLUC = {"name": "Glucose", "value": 90.0, "unit": "mg/dL"}


def item(file="a.png", tenant="Clinic_A", biomarkers=(HEMO, GLUC), ref="P1", day="2024-03-01"):
    return {
        "file": file,
        "tenant_id": tenant,
        "patient_ref": ref,
        "report_date": day,
        "biomarkers": list(biomarkers),
    }


def result(
    markers=((13.5, "g/dL"), (90.0, "mg/dL")), tenant="Clinic_A", ref="P1", day=date(2024, 3, 1), extra=()
):
    names = ["Hemoglobin", "Glucose"]
    biomarkers = [
        Biomarker(name=n, value=v, unit=u, flag="NORMAL") for n, (v, u) in zip(names, markers, strict=False)
    ]
    biomarkers += [Biomarker(name=n, value=1.0, unit="x", flag="NORMAL") for n in extra]
    return LabExtractionResult(
        tenant_id=tenant,
        patient_ref=ref,
        report_date=day,
        biomarkers=biomarkers,
        method="VLM_NIM",
        latency_ms=0.0,
    )


class FakeParse:
    """Replies by image bytes; records every call."""

    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def __call__(self, ctx, image_bytes, method, llm):
        self.calls.append((ctx, image_bytes, method, llm))
        reply = self.replies[image_bytes]
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_clock(*values):
    it = iter(values)
    return lambda: next(it)


def run(tmp_path, truth, replies, clock_values, models=None, llm=None, run_info=None):
    for entry in truth:
        (tmp_path / entry["file"]).write_bytes(entry["file"].encode())
    out = tmp_path / "res" / "vision.json"
    parse = FakeParse({k.encode(): v for k, v in replies.items()})
    data = vision_bench(
        tmp_path,
        truth,
        llm or FakeLLM([]),
        out,
        run_info or {"git_commit": "abc"},
        models or {"VLM_NIM": "vlm-x", "OCR_LLM": "ocr-y"},
        parse=parse,
        clock=make_clock(*clock_values),
    )
    return data, parse, out


def single(tmp_path, truth_item, reply, clock_values=(0.0, 0.1) * 2):
    data, _, _ = run(tmp_path, [truth_item], {truth_item["file"]: reply}, clock_values)
    return data["methods"]["VLM_NIM"]["images"][0]


def test_accuracy_counts_every_truth_field_of_failed_images(tmp_path):
    truth = [item("a.png"), item("b.png")]
    replies = {
        "a.png": result(markers=((13.5, "g/dL"), (99.0, "mg/dl"))),  # wrong glucose value and unit
        "b.png": VisionParseError("unreadable"),
    }
    data, _, _ = run(tmp_path, truth, replies, [0.0, 0.1, 5.0, 5.9] * 2)
    entry = data["methods"]["VLM_NIM"]
    assert entry["fields_total"] == 12
    assert entry["fields_correct"] == 4
    assert entry["field_accuracy"] == 4 / 12
    assert entry["n_failed"] == 1
    assert entry["n_images"] == 2
    ok, failed = entry["images"]
    assert ok["wrong"] == ["Glucose.unit", "Glucose.value"]
    assert failed["file"] == "b.png"
    assert failed["error"] == "VisionParseError"
    assert failed["latency_ms"] == pytest.approx(900.0)
    assert "wrong" not in failed


def test_field_accuracy_is_none_without_images(tmp_path):
    data, _, _ = run(tmp_path, [], {}, [])
    assert data["methods"]["VLM_NIM"]["field_accuracy"] is None
    assert data["methods"]["VLM_NIM"]["fields_total"] == 0
    assert data["n_images"] == 0


def test_perfect_result_scores_all_fields(tmp_path):
    image = single(tmp_path, item(), result())
    assert image["fields"] == 6
    assert image["correct"] == 6
    assert image["wrong"] == []
    assert image["extra_biomarkers"] == []


def test_tenant_id_is_not_a_scored_field(tmp_path):
    data, _, _ = run(tmp_path, [item()], {"a.png": result(tenant="Clinic_A")}, [0.0, 0.1] * 2)
    assert data["methods"]["VLM_NIM"]["fields_total"] == 6
    assert "tenant_id" in data["field_definition"]


def test_truth_with_no_biomarkers_has_two_fields(tmp_path):
    image = single(tmp_path, item(biomarkers=()), result(markers=()))
    assert image["fields"] == 2


def test_missing_biomarker_makes_value_and_unit_wrong(tmp_path):
    image = single(tmp_path, item(), result(markers=((13.5, "g/dL"),)))
    assert image["wrong"] == ["Glucose.unit", "Glucose.value"]
    assert image["correct"] == 4
    assert image["fields"] == 6


def test_extra_biomarker_is_listed_and_not_scored(tmp_path):
    image = single(tmp_path, item(), result(extra=("WBC", "HbA1c")))
    assert image["extra_biomarkers"] == ["HbA1c", "WBC"]
    assert image["fields"] == 6
    assert image["correct"] == 6


def test_value_tolerance_is_1e_9(tmp_path):
    near = single(tmp_path, item(), result(markers=((13.5 + 1e-12, "g/dL"), (90.0, "mg/dL"))))
    assert near["wrong"] == []
    off = single(tmp_path, item(), result(markers=((13.51, "g/dL"), (90.0, "mg/dL"))))
    assert off["wrong"] == ["Hemoglobin.value"]


def test_unit_and_patient_ref_compare_exactly(tmp_path):
    image = single(tmp_path, item(), result(markers=((13.5, "G/dL"), (90.0, "mg/dL")), ref="p1"))
    assert image["wrong"] == ["Hemoglobin.unit", "patient_ref"]


def test_report_date_is_compared_as_iso_string(tmp_path):
    assert single(tmp_path, item(day="2024-03-01"), result(day=date(2024, 3, 1)))["wrong"] == []
    assert single(tmp_path, item(day="2024-03-01"), result(day=date(2024, 3, 2)))["wrong"] == ["report_date"]
    assert single(tmp_path, item(day="2024-03-01"), result(day=None))["wrong"] == ["report_date"]


def test_null_truth_fields_match_null_results(tmp_path):
    image = single(tmp_path, item(ref=None, day=None), result(ref=None, day=None))
    assert image["wrong"] == []


def test_latency_comes_from_two_clock_reads_around_parse(tmp_path):
    image = single(tmp_path, item(), result(), clock_values=(10.0, 10.25, 20.0, 20.5))
    assert image["latency_ms"] == 250.0


def test_latency_summary_covers_parsed_images_only(tmp_path):
    truth = [item("a.png"), item("b.png"), item("c.png")]
    replies = {"a.png": result(), "b.png": VisionParseError("x"), "c.png": result()}
    clock = [0.0, 0.1, 0.0, 1000.0, 0.0, 0.3] * 2
    data, _, _ = run(tmp_path, truth, replies, clock)
    entry = data["methods"]["OCR_LLM"]
    assert entry["latency_ms"]["n"] == 2
    assert entry["latency_ms"]["mean"] == pytest.approx(200.0)
    assert entry["latency_ms"]["median"] == pytest.approx(200.0)
    assert entry["images"][1]["latency_ms"] == pytest.approx(1_000_000.0)


def test_latency_summary_is_empty_when_every_image_fails(tmp_path):
    data, _, _ = run(tmp_path, [item()], {"a.png": VisionParseError("x")}, [0.0, 0.1] * 2)
    assert data["methods"]["VLM_NIM"]["latency_ms"] == {"n": 0, "mean": None, "median": None}


def test_error_name_includes_the_cause(tmp_path):
    try:
        raise VisionParseError("bad") from ValueError("inner")
    except VisionParseError as error:
        boom = error
    image = single(tmp_path, item(), boom)
    assert image["error"] == "VisionParseError <- ValueError"


def test_non_aegis_exception_is_recorded_and_run_goes_on(tmp_path):
    truth = [item("a.png"), item("b.png")]
    data, _, _ = run(tmp_path, truth, {"a.png": RuntimeError("secret"), "b.png": result()}, [0.0, 0.1] * 4)
    images = data["methods"]["VLM_NIM"]["images"]
    assert images[0]["error"] == "RuntimeError"
    assert "secret" not in json.dumps(data)
    assert images[1]["correct"] == 6


def test_both_methods_run_in_order_with_ctx_bytes_and_llm(tmp_path):
    truth = [item("a.png", "Clinic_A"), item("b.png", "Clinic_B")]
    llm = FakeLLM([])
    replies = {"a.png": result(), "b.png": result(tenant="Clinic_B")}
    _, parse, _ = run(tmp_path, truth, replies, [0.0, 0.1] * 4, llm=llm)
    assert [(c[2], c[1]) for c in parse.calls] == [
        ("VLM_NIM", b"a.png"),
        ("VLM_NIM", b"b.png"),
        ("OCR_LLM", b"a.png"),
        ("OCR_LLM", b"b.png"),
    ]
    for ctx, _, _method, passed_llm in parse.calls:
        assert passed_llm is llm
        assert ctx.mode == "CLOUD_NIM"
    assert [c[0].tenant_id for c in parse.calls] == ["Clinic_A", "Clinic_B"] * 2
    assert parse.calls[0][0].trace_id == "vision-bench-VLM_NIM-a.png"
    assert parse.calls[3][0].trace_id == "vision-bench-OCR_LLM-b.png"


def test_models_and_run_are_recorded(tmp_path):
    info = {"git_commit": "abc", "mode": "CLOUD_NIM"}
    data, _, _ = run(tmp_path, [item()], {"a.png": result()}, [0.0, 0.1] * 2, run_info=info)
    assert data["methods"]["VLM_NIM"]["model"] == "vlm-x"
    assert data["methods"]["OCR_LLM"]["model"] == "ocr-y"
    assert data["methods"]["VLM_NIM"]["method"] == "VLM_NIM"
    assert list(data["methods"]) == ["VLM_NIM", "OCR_LLM"]
    assert data["run"] == info


def test_missing_image_file_raises_oserror(tmp_path):
    parse = FakeParse({})
    with pytest.raises(OSError):
        vision_bench(
            tmp_path,
            [item("nope.png")],
            FakeLLM([]),
            tmp_path / "o.json",
            {},
            {},
            parse=parse,
            clock=make_clock(),
        )
    assert parse.calls == []


def test_notes_and_definitions_are_present(tmp_path):
    data, _, _ = run(tmp_path, [item()], {"a.png": result()}, [0.0, 0.1] * 2)
    assert data["benchmark"] == "vision_accuracy"
    assert data["n_images"] == 1
    assert "failed" in data["accuracy_denominator"]
    assert data["field_definition"]
    assert data["latency_note"]


def test_out_file_equals_returned_dict_and_ends_with_newline(tmp_path):
    data, _, out = run(tmp_path, [item()], {"a.png": result()}, [0.0, 0.1] * 2)
    text = out.read_text(encoding="utf-8")
    assert json.loads(text) == data
    assert text == json.dumps(data, indent=2, allow_nan=False) + "\n"


def write_truth(path: Path, data) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_truth_returns_valid_items(tmp_path):
    items = [item("a.png"), item("b.png", "Clinic_B", ref=None, day=None)]
    assert load_truth(write_truth(tmp_path / "t.json", items)) == items


@pytest.mark.parametrize(
    "bad",
    [
        {"file": "a.png"},
        [{**item(), "file": None}],
        [{k: v for k, v in item().items() if k != "file"}],
        [item(tenant="clinic_a")],
        [item(tenant="Clinic_C")],
    ],
)
def test_load_truth_rejects_bad_shapes(tmp_path, bad):
    with pytest.raises(ValueError):
        load_truth(write_truth(tmp_path / "t.json", bad))


def test_main_missing_truth_exits_1_before_settings_or_network(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("settings or network touched")

    monkeypatch.setattr("eval.run_vision_bench.settings_or_exit", forbidden)
    monkeypatch.setattr("eval.run_vision_bench.cloud_llm", forbidden)
    out = tmp_path / "v.json"
    argv = ["run_vision_bench", "--truth", str(tmp_path / "missing.json"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    assert not out.exists()
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
