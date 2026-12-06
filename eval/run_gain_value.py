"""Gain of AegisMed over the vanilla RAG baseline, and what it means for its users.

Run ``python -m eval.run_gain_value`` to write eval/results/gain_value.json. It holds two parts.

The relative change of each RAGAS metric, from eval/results/ragas_vanilla.json and
eval/results/ragas_aegismed.json: for each of the three RAGAS scores (faithfulness, answer_relevancy,
context_precision; METRICS of eval/run_ragas.py), "ragas_<metric>_relative_change" is
(aegismed - vanilla) / vanilla. Any other key in the files, such as the leak count other_clinic_passages,
gets none; so does a score missing from either file, not a number, or with vanilla 0.

"user_gains": five entries computed from the result files (the RAGAS files, vision_accuracy.json,
atlaskv_cloud.json, sql_accuracy.json) and the question list, each with the formula and the files it
comes from. Every value is stored unrounded.

A mean that is JSON null (a method that failed on every image) is read as null, and so is every value
derived from it. A ratio whose denominator is 0, or whose input is null, is null too. A missing key, or
a value that is not a finite number or a valid count, still fails with a message naming the file and key.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from eval.run_ragas import METRICS

DEFAULT_RESULTS_DIR = Path("eval/results")
OUT_NAME = "gain_value.json"
VANILLA_NAME = "ragas_vanilla.json"
AEGISMED_NAME = "ragas_aegismed.json"
VISION_NAME = "vision_accuracy.json"
ATLASKV_NAME = "atlaskv_cloud.json"
SQL_NAME = "sql_accuracy.json"
DEFAULT_QUESTIONS = Path("eval/data/rag_questions.jsonl")
MS_PER_S = 1000
LEAK_KEY = "other_clinic_passages"


def _scores(path: Path) -> dict:
    """The JSON object in the file; OSError when it cannot be read, ValueError when it is no JSON object."""
    data = json.loads(path.read_bytes().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return data


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def gain_value(results_dir: Path) -> dict[str, float]:
    """The relative change of each of the three RAGAS scores both files hold as a number, vanilla not 0."""
    vanilla = _scores(Path(results_dir) / VANILLA_NAME)
    aegismed = _scores(Path(results_dir) / AEGISMED_NAME)
    return {
        f"ragas_{metric}_relative_change": (aegismed[metric] - vanilla[metric]) / vanilla[metric]
        for metric in METRICS
        if _number(vanilla.get(metric)) and _number(aegismed.get(metric)) and vanilla[metric] != 0
    }


def _fail(name: str, key: str, why: str) -> ValueError:
    return ValueError(f"{name}: {key} {why}")


def _get(data: dict, name: str, key: str) -> object:
    """The value at the dotted key; ValueError naming the file and key when a step is missing."""
    value: object = data
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise _fail(name, key, "is missing")
        value = value[part]
    return value


def _num(data: dict, name: str, key: str) -> float:
    value = _get(data, name, key)
    if not _number(value):
        raise _fail(name, key, "is not a finite number")
    return value


def _mean(data: dict, name: str, key: str) -> float | None:
    """The finite number at the key, or None when the key holds JSON null; ValueError otherwise."""
    return None if _get(data, name, key) is None else _num(data, name, key)


def _count(data: dict, name: str, key: str, minimum: int = 0) -> int:
    value = _get(data, name, key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise _fail(name, key, "is not a valid count")
    return value


def _minus(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    """None when an input is None or the denominator is 0."""
    return None if numerator is None or not denominator else numerator / denominator


def _question_count(path: Path) -> int:
    count = 0
    for line in path.read_bytes().decode("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f"{path.name}: a line is not valid JSON") from None
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: a line is not a JSON object")
        count += 1
    return count


def _leaks(results_dir: Path, questions_path: Path) -> dict:
    vanilla = _count(_scores(results_dir / VANILLA_NAME), VANILLA_NAME, LEAK_KEY)
    aegismed = _count(_scores(results_dir / AEGISMED_NAME), AEGISMED_NAME, LEAK_KEY)
    return {
        "questions": _question_count(questions_path),
        "vanilla": vanilla,
        "aegismed": aegismed,
        "removed": vanilla - aegismed,
        "removed_fraction": _ratio(vanilla - aegismed, vanilla),
        "formula": "removed = vanilla - aegismed; removed_fraction = removed / vanilla",
        "sources": [VANILLA_NAME, AEGISMED_NAME, questions_path.name],
    }


def _method(vision: dict, method: str) -> dict:
    prefix = f"methods.{method}."
    return {
        "mean_ms": _mean(vision, VISION_NAME, prefix + "latency_ms.mean"),
        "correct": _count(vision, VISION_NAME, prefix + "fields_correct"),
        "total": _count(vision, VISION_NAME, prefix + "fields_total"),
        "images": _count(vision, VISION_NAME, prefix + "n_images"),
    }


def _reading(vlm: dict, ocr: dict) -> dict:
    saved = _minus(vlm["mean_ms"], ocr["mean_ms"])
    return {
        "reports": ocr["images"],
        "vlm_nim_mean_ms": vlm["mean_ms"],
        "ocr_llm_mean_ms": ocr["mean_ms"],
        "saved_ms": saved,
        "saved_s": _ratio(saved, MS_PER_S),
        "saved_fraction": _ratio(saved, vlm["mean_ms"]),
        "vlm_nim_fields_correct": vlm["correct"],
        "ocr_llm_fields_correct": ocr["correct"],
        "fields_total": ocr["total"],
        "formula": (
            "saved_ms = vlm_nim_mean_ms - ocr_llm_mean_ms; saved_s = saved_ms / MS_PER_S; "
            "saved_fraction = saved_ms / vlm_nim_mean_ms"
        ),
        "sources": [VISION_NAME],
    }


def _per_report(ocr: dict) -> dict:
    return {
        "fields_correct": ocr["correct"],
        "reports": ocr["images"],
        "per_report": _ratio(ocr["correct"], ocr["images"]),
        "formula": "per_report = fields_correct / reports",
        "sources": [VISION_NAME],
    }


def _vision_entries(results_dir: Path) -> tuple[dict, dict]:
    vision = _scores(results_dir / VISION_NAME)
    vlm, ocr = _method(vision, "VLM_NIM"), _method(vision, "OCR_LLM")
    for field, key in (("total", "fields_total"), ("images", "n_images")):
        if vlm[field] != ocr[field]:
            raise _fail(VISION_NAME, f"methods.*.{key}", "differs between VLM_NIM and OCR_LLM")
    return _reading(vlm, ocr), _per_report(ocr)


def _kg_context(results_dir: Path) -> dict:
    kg = _scores(results_dir / ATLASKV_NAME)
    chars = {m: _mean(kg, ATLASKV_NAME, f"summary.{m}.sent_chars.mean") for m in ("full", "pruned")}
    ms = {m: _mean(kg, ATLASKV_NAME, f"summary.{m}.latency_ms.mean") for m in ("full", "pruned")}
    saved_chars = _minus(chars["full"], chars["pruned"])
    saved_ms = _minus(ms["full"], ms["pruned"])
    return {
        "questions": _count(kg, ATLASKV_NAME, "n_questions"),
        "full_sent_chars_mean": chars["full"],
        "pruned_sent_chars_mean": chars["pruned"],
        "chars_saved": saved_chars,
        "chars_saved_fraction": _ratio(saved_chars, chars["full"]),
        "full_latency_ms_mean": ms["full"],
        "pruned_latency_ms_mean": ms["pruned"],
        "latency_saved_ms": saved_ms,
        "latency_saved_fraction": _ratio(saved_ms, ms["full"]),
        "formula": (
            "chars_saved = full_sent_chars_mean - pruned_sent_chars_mean; "
            "chars_saved_fraction = chars_saved / full_sent_chars_mean; "
            "latency_saved_ms = full_latency_ms_mean - pruned_latency_ms_mean; "
            "latency_saved_fraction = latency_saved_ms / full_latency_ms_mean"
        ),
        "sources": [ATLASKV_NAME],
    }


def _sql(results_dir: Path) -> dict:
    sql = _scores(results_dir / SQL_NAME)
    accuracy = _num(sql, SQL_NAME, "execution_accuracy")
    if not 0 <= accuracy <= 1:
        raise _fail(SQL_NAME, "execution_accuracy", "is outside the range zero to one")
    questions = _count(sql, SQL_NAME, "questions", minimum=1)
    return {
        "questions": questions,
        "execution_accuracy": accuracy,
        "answered_correctly": round(accuracy * questions),
        "formula": "answered_correctly = execution_accuracy * questions, rounded to a whole number",
        "sources": [SQL_NAME],
    }


def user_gains(results_dir: Path, questions_path: Path) -> dict[str, dict]:
    """The five user gains with their formulas, computed from the result files and the question list."""
    results_dir = Path(results_dir)
    reading, per_report = _vision_entries(results_dir)
    return {
        "other_clinic_passages": _leaks(results_dir, Path(questions_path)),
        "lab_report_reading_time": reading,
        "fields_read_per_report": per_report,
        "kg_context": _kg_context(results_dir),
        "sql_without_writing_sql": _sql(results_dir),
    }


def main(argv: list[str] | None = None) -> int:
    """Writes results_dir / gain_value.json; 0 on success, else 1 after one plain line on stderr."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    args = parser.parse_args(argv)
    results_dir = args.results_dir
    out = results_dir / OUT_NAME
    try:
        gains = gain_value(results_dir)
        report = {**gains, "user_gains": user_gains(results_dir, args.questions)}
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as error:
        # A ValueError names only a file and a key; an OSError may hold a path, so only its type shows.
        reason = str(error) if isinstance(error, ValueError) else type(error).__name__
        print(f"Could not compute the gain from {results_dir.as_posix()}: {reason}.", file=sys.stderr)
        return 1
    summary = f"{len(gains)} relative changes and {len(report['user_gains'])} user gains"
    print(f"{summary} -> {out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
