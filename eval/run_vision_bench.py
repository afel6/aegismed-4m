"""Field accuracy and latency of the two lab-report readers on the test images.

Run ``python -m eval.run_vision_bench`` to read every image in eval/data/lab_reports with the vision
model (VLM_NIM) and with OCR plus the chat model (OCR_LLM), compare the result with
ground_truth.json and write eval/results/vision_accuracy.json.
"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

from eval.bench_common import (
    CLOUD,
    cloud_llm,
    error_name,
    fail,
    run_info,
    stop_reason,
    summary_ms,
    write_json,
)
from src.core.constants import TENANTS
from src.core.errors import AegisError
from src.core.schemas import LabExtractionResult, TenantContext
from src.core.settings import settings_or_exit
from src.vision.vision_parser import ocr_image, parse_lab_report

DEFAULT_IMAGES = Path("eval/data/lab_reports")
DEFAULT_TRUTH = DEFAULT_IMAGES / "ground_truth.json"
DEFAULT_OUT = Path("eval/results/vision_accuracy.json")
METHODS = ("VLM_NIM", "OCR_LLM")
REL_TOL = 1e-9
ABS_TOL = 1e-9
MS_PER_S = 1000

FIELD_DEFINITION = (
    "A field is patient_ref, report_date (ISO string or null), or the value and the unit of each biomarker "
    "named in the ground truth (NAME.value, NAME.unit). Values match within 1e-9; everything else matches "
    "exactly. tenant_id is not scored: the caller gives it, it comes from the context, not from the image."
)
ACCURACY_DENOMINATOR = (
    "field_accuracy = correct fields / all truth fields of all images; a failed image counts every one of "
    "its fields as wrong."
)
LATENCY_NOTE = (
    "The clock is read around each parse call; mean and median cover parsed images only, failed images "
    "are listed with their own latency."
)
_MISSING = object()


def _is_str_or_none(value: object) -> bool:
    return value is None or isinstance(value, str)


def _check_biomarker(marker: object) -> None:
    if not isinstance(marker, dict):
        raise ValueError("biomarker is not an object")
    value = marker.get("value")
    if not isinstance(marker.get("name"), str) or not isinstance(marker.get("unit"), str):
        raise ValueError("biomarker name or unit is not a string")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("biomarker value is not a number")


def _check_item(item: object) -> None:
    if not isinstance(item, dict):
        raise ValueError("truth item is not an object")
    if not isinstance(item.get("file"), str):
        raise ValueError("truth item has no file name")
    if item.get("tenant_id") not in TENANTS:
        raise ValueError("truth item has an unknown tenant_id")
    for key in ("patient_ref", "report_date"):
        if key not in item or not _is_str_or_none(item[key]):
            raise ValueError(f"truth item has a bad {key}")
    markers = item.get("biomarkers")
    if not isinstance(markers, list):
        raise ValueError("truth item has no biomarker list")
    for marker in markers:
        _check_biomarker(marker)


def load_truth(path: Path) -> list[dict]:
    """The ground-truth items of the test images; ValueError when the file is not shaped as expected."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("ground truth is not a list")
    for item in data:
        _check_item(item)
    return data


def truth_fields(item: dict) -> dict[str, object]:
    """The scored fields the ground truth gives for one image."""
    fields: dict[str, object] = {"patient_ref": item["patient_ref"], "report_date": item["report_date"]}
    for marker in item["biomarkers"]:
        fields[f"{marker['name']}.value"] = marker["value"]
        fields[f"{marker['name']}.unit"] = marker["unit"]
    return fields


def result_fields(result: LabExtractionResult) -> dict:
    """The same fields as the reader returned them; the first biomarker of a name counts."""
    day = result.report_date.isoformat() if result.report_date is not None else None
    fields: dict = {"patient_ref": result.patient_ref, "report_date": day}
    for marker in result.biomarkers:
        fields.setdefault(f"{marker.name}.value", marker.value)
        fields.setdefault(f"{marker.name}.unit", marker.unit)
    return fields


def _matches(key: str, expected: object, got: object) -> bool:
    if got is _MISSING:
        return False
    if key.endswith(".value"):
        return math.isclose(got, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL)  # type: ignore[arg-type]
    return got == expected


def score_image(item: dict, result: LabExtractionResult) -> dict:
    """How many truth fields the result gets right, which are wrong, and the biomarkers it adds."""
    expected = truth_fields(item)
    got = result_fields(result)
    wrong = sorted(key for key, want in expected.items() if not _matches(key, want, got.get(key, _MISSING)))
    known = {marker["name"] for marker in item["biomarkers"]}
    extra = sorted({marker.name for marker in result.biomarkers} - known)
    return {
        "fields": len(expected),
        "correct": len(expected) - len(wrong),
        "wrong": wrong,
        "extra_biomarkers": extra,
    }


def _read_image(
    images_dir: Path, item: dict, method: str, llm, parse: Callable, clock: Callable[[], float]
) -> dict:
    image_bytes = (images_dir / item["file"]).read_bytes()
    ctx = TenantContext(
        tenant_id=item["tenant_id"], trace_id=f"vision-bench-{method}-{item['file']}", mode=CLOUD
    )
    started = clock()
    try:
        result, error = parse(ctx, image_bytes, method, llm), None
    except Exception as caught:  # a reader failure is a result of the benchmark: record its kind, go on
        result, error = None, error_name(caught)
    latency_ms = (clock() - started) * MS_PER_S
    if error is not None:
        return {"file": item["file"], "latency_ms": latency_ms, "error": error}
    return {"file": item["file"], "latency_ms": latency_ms, **score_image(item, result)}


def _method_entry(
    method: str,
    models: dict[str, str],
    images_dir: Path,
    truth: list[dict],
    llm,
    parse: Callable,
    clock: Callable,
) -> dict:
    images = [_read_image(images_dir, item, method, llm, parse, clock) for item in truth]
    total = sum(len(truth_fields(item)) for item in truth)
    correct = sum(image.get("correct", 0) for image in images)
    parsed = [image["latency_ms"] for image in images if "error" not in image]
    return {
        "method": method,
        "model": models[method],
        "n_images": len(images),
        "n_failed": len(images) - len(parsed),
        "fields_total": total,
        "fields_correct": correct,
        "field_accuracy": correct / total if total else None,
        "latency_ms": summary_ms(parsed),
        "images": images,
    }


def vision_bench(
    images_dir: Path,
    truth: list[dict],
    llm,
    out: Path,
    run: dict,
    models: dict[str, str],
    parse: Callable = parse_lab_report,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Reads every image with both methods, scores it against the truth, writes the result to out."""
    methods = {
        method: _method_entry(method, models, images_dir, truth, llm, parse, clock) for method in METHODS
    }
    data = {
        "benchmark": "vision_accuracy",
        "field_definition": FIELD_DEFINITION,
        "accuracy_denominator": ACCURACY_DENOMINATOR,
        "latency_note": LATENCY_NOTE,
        "n_images": len(truth),
        "methods": methods,
        "run": run,
    }
    write_json(out, data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        truth = load_truth(args.truth)
        settings = settings_or_exit()
        llm = cloud_llm(settings)
        if truth:
            ocr_image((args.images / truth[0]["file"]).read_bytes())  # warm the OCR engine, untimed
        models = {"VLM_NIM": settings.NIM_VISION_MODEL, "OCR_LLM": f"RapidOCR + {settings.NIM_CHAT_MODEL}"}
        run = {**run_info(), "mode": CLOUD, "ocr_engine_warmed_before_timing": True}
        data = vision_bench(args.images, truth, llm, args.out, run, models)
    except (OSError, ValueError, AegisError) as error:
        fail(
            f"Vision benchmark stopped: {stop_reason(error)} (check {args.truth.as_posix()} and the images)."
        )
    summary = ", ".join(f"{m} {e['field_accuracy']}" for m, e in data["methods"].items())
    print(f"{data['n_images']} images, field accuracy: {summary} -> {args.out.as_posix()}", file=sys.stdout)


if __name__ == "__main__":
    main()
