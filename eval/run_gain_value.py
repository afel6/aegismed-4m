"""Gain of AegisMed over the vanilla RAG baseline, as the relative change of each RAGAS metric.

Run ``python -m eval.run_gain_value`` to write eval/results/gain_value.json from
eval/results/ragas_vanilla.json and eval/results/ragas_aegismed.json: for each of the three RAGAS scores
(faithfulness, answer_relevancy, context_precision; METRICS of eval/run_ragas.py),
"ragas_<metric>_relative_change" is (aegismed - vanilla) / vanilla. Any other key in the files, such as the
leak count other_clinic_passages, gets none; so does a score missing from either file, not a number, or with
vanilla 0.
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


def main(argv: list[str] | None = None) -> int:
    """Writes results_dir / gain_value.json; 0 on success, else 1 after one plain line on stderr."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    results_dir = parser.parse_args(argv).results_dir
    out = results_dir / OUT_NAME
    try:
        gains = gain_value(results_dir)
        out.write_text(json.dumps(gains, indent=2) + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as error:
        print(
            f"Could not compute the gain from {results_dir.as_posix()}: {type(error).__name__}.",
            file=sys.stderr,
        )
        return 1
    print(f"{len(gains)} relative changes -> {out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
