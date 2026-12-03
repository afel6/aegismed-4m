"""Benchmark runner: runs every benchmark, then writes the report tables from the result files.

Owner: M8. What it must do, and the acceptance tests that check it, are in
docs/tasks/M8.md. No number in the tables is typed by hand: each cell is a result file's own value.
"""

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path

from eval import run_atlaskv_bench, run_kg_stats, run_rdl_graph, run_vision_bench
from eval.baselines import flat_readmission as flat
from src.core.constants import TENANTS
from src.data import load_ehr_data as ehr

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# The result files the report tables are written from, in table order.
RESULT_FILES = (
    "readmission_flat.json",
    "rdl_graph.json",
    "ragas_vanilla.json",
    "ragas_aegismed.json",
    "sql_accuracy.json",
    "vision_accuracy.json",
    "atlaskv_cloud.json",
    "kg_triples.json",
)
TABLES_NAME = "report_tables.md"
NOT_RUN = "not run"

# The reported run: M2's command-line defaults, the cohort the database is seeded with and the graph model
# uses.
COHORT_PATIENTS = 400
COHORT_SEED = 42


def readmission_flat() -> dict:
    """The flat baseline on both clinics' cohorts, written into RESULTS_DIR."""
    cohorts = {tenant: ehr.generate_cohort(tenant, COHORT_PATIENTS, COHORT_SEED) for tenant in TENANTS}
    return flat.run_flat_readmission(cohorts, RESULTS_DIR, COHORT_SEED)


# The benchmarks main runs, by name: the benchmark `x` writes `x.json` into RESULTS_DIR.
# Each script's main reads its defaults (this runner takes no arguments) and ends with SystemExit on failure,
# after printing the reason on stderr; run_benchmarks logs it as failed and goes on.
BENCHMARKS: dict[str, Callable[[], object]] = {
    "readmission_flat": readmission_flat,
    "rdl_graph": run_rdl_graph.main,
    "kg_triples": run_kg_stats.main,
    "vision_accuracy": run_vision_bench.main,
    "atlaskv_cloud": run_atlaskv_bench.main,
}


def run_benchmarks(
    benchmarks: dict[str, Callable[[], object]], log: Callable[[str], None] = print
) -> dict[str, str]:
    """Runs each benchmark in order, going on when one raises; returns name to "ok" or "failed"."""
    outcome = {}
    for name, benchmark in benchmarks.items():
        try:
            benchmark()
        except (Exception, SystemExit) as error:
            outcome[name] = "failed"
            log(f"{name}: failed ({type(error).__name__}: {error})")
        else:
            outcome[name] = "ok"
            log(f"{name}: ok")
    return outcome


def write_report_tables(results_dir: Path, out_path: Path) -> list[str]:
    """Writes a markdown table per result file; returns the files that were not run, missing or unusable."""
    sections, not_run = [], []
    for name in RESULT_FILES:
        result = _usable(Path(results_dir) / name)
        if result is None:
            not_run.append(name)
        sections.append("\n".join([f"## {name}", "", *(_table(result) if result else [NOT_RUN])]))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "# Report tables\n\nWritten by eval/run_all_benchmarks.py from eval/results.\n\n"
    out_path.write_text(text + "\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")
    return not_run


def main(argv: list[str] | None = None) -> int:
    """Runs BENCHMARKS and writes RESULTS_DIR / "report_tables.md"; 0 when every benchmark is ok, else 1."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    outcome = run_benchmarks(BENCHMARKS)
    out_path = RESULTS_DIR / TABLES_NAME
    try:
        write_report_tables(RESULTS_DIR, out_path)
    except OSError as error:
        print(f"Could not write {out_path}: {error.strerror or error}")
        return 1
    return 0 if all(status == "ok" for status in outcome.values()) else 1


def _usable(path: Path) -> dict | None:
    """The non-empty JSON object in the file; None if missing, not UTF-8 JSON, NaN, Infinity or empty."""
    try:
        result = json.loads(
            path.read_bytes().decode("utf-8"), parse_constant=_refuse_constant, parse_float=_finite
        )
    except (OSError, ValueError):  # missing file, bad UTF-8, bad JSON, NaN or Infinity
        return None
    return result if isinstance(result, dict) and result else None


def _refuse_constant(text: str) -> None:
    raise ValueError(f"{text} is no number")


def _finite(text: str) -> float:
    """A JSON float; ValueError for one too large to be finite, such as 1e400."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is not finite")
    return value


def _table(result: dict) -> list[str]:
    """A per-clinic table when every value is an object, else a metric/value table; file order kept."""
    if all(isinstance(value, dict) for value in result.values()):
        columns = list(dict.fromkeys(key for entry in result.values() for key in entry))
        rows = [[clinic, *(_cell(entry.get(key)) for key in columns)] for clinic, entry in result.items()]
        return _markdown(["clinic", *columns], rows)
    return _markdown(["metric", "value"], [[key, _cell(value)] for key, value in result.items()])


def _markdown(header: list[str], rows: list[list[str]]) -> list[str]:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    return [line(header), line(["---"] * len(header)), *(line(row) for row in rows)]


def _cell(value: object) -> str:
    """The value as json.dumps writes it, a string without its quotes, null as n/a; kept inside its cell."""
    if value is None:
        return "n/a"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


if __name__ == "__main__":
    raise SystemExit(main())
