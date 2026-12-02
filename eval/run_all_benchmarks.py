"""Benchmark runner: runs every benchmark, then writes the report tables from the result files.

Owner: M8. What it must do, and the acceptance tests that check it, are in docs/tasks/M8.md.
"""

from collections.abc import Callable, Collection
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# The result files the report tables are written from, in table order.
RESULT_FILES = ("readmission_flat.json", "ragas_vanilla.json", "ragas_aegismed.json", "sql_accuracy.json")
# The benchmarks main runs, by name: the benchmark `x` writes `x.json` into RESULTS_DIR.
BENCHMARKS: dict[str, Callable[[], object]] = {}


def run_benchmarks(
    benchmarks: dict[str, Callable[[], object]], log: Callable[[str], None] = print
) -> dict[str, str]:
    """Runs each benchmark in order, going on when one raises; returns name to "ok" or "failed"."""
    raise NotImplementedError("M8: see docs/tasks/M8.md")


def write_report_tables(results_dir: Path, out_path: Path, failed: Collection[str] = ()) -> list[str]:
    """Writes a markdown table per result file; returns the files that were not run, missing or unusable."""
    raise NotImplementedError("M8: see docs/tasks/M8.md")


def main(argv: list[str] | None = None) -> int:
    """Runs BENCHMARKS and writes RESULTS_DIR / "report_tables.md"; 0 when every benchmark is ok, else 1."""
    raise NotImplementedError("M8: see docs/tasks/M8.md")


if __name__ == "__main__":
    raise SystemExit(main())
