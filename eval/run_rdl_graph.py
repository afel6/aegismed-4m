"""Readmission results of the per-clinic graph neural network on a patient-level split.

Run ``python -m eval.run_rdl_graph`` to write eval/results/rdl_graph.json: for each clinic the metrics of
ReadmissionGNN trained on synthetic cohorts, one entry per clinic and no other key (the shape of M8's
readmission_flat.json), and beside it eval/results/rdl_graph_run.json: the commit, the time, the seed,
the model and the split rule of the run.
"""

import argparse
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

from eval.baselines.flat_readmission import TEST_SHARE, split_by_patient
from eval.bench_common import fail, run_info, write_json
from src.core.constants import TENANTS
from src.data.load_ehr_data import generate_cohort
from src.rdl.graph import Rows
from src.rdl.train import EPOCHS, run_rdl

SEED = 42
N_PATIENTS = 400
DEFAULT_OUT = Path("eval/results/rdl_graph.json")
_MODEL = "ReadmissionGNN (PyG heterogeneous GNN, one per clinic)"
_SPLIT_NOTE = (
    "split_by_patient of eval/baselines/flat_readmission.py, the split the flat baseline uses: whole "
    "patients go to one side, the test patients are drawn with a numpy default_rng permutation of the "
    "sorted patient ids, so both readmission models score the same test patients."
)


def run_path(out: Path) -> Path:
    """Where the run block of the result file `out` is written: beside it, `<stem>_run.json`."""
    return out.with_name(f"{out.stem}_run.json")


def rdl_graph(
    cohorts: Mapping[str, Rows], out: Path, seed: int, run: dict, train: Callable = run_rdl
) -> dict:
    """Trains one graph model per clinic, writes the per-clinic metrics to out and the run block beside it.

    Returns the per-clinic metrics, the content of out.
    """
    with tempfile.TemporaryDirectory() as work_dir:
        per_clinic = train(cohorts, Path(work_dir), seed, split=split_by_patient)
    block = {
        **run,
        "results_file": out.name,
        "benchmark": "rdl_graph",
        "model": _MODEL,
        "epochs": EPOCHS,
        "cohort_generator": "src.data.load_ehr_data.generate_cohort",
        "n_patients": N_PATIENTS,
        "cohort_seed": SEED,
        "seed": seed,
        "test_share": TEST_SHARE,
        "split": _SPLIT_NOTE,
    }
    write_json(out, per_clinic)
    write_json(run_path(out), block)
    return per_clinic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        run = run_info()
        cohorts = {tenant: generate_cohort(tenant, N_PATIENTS, SEED) for tenant in TENANTS}
        result = rdl_graph(cohorts, args.out, SEED, run)
    except (OSError, ValueError) as error:
        fail(f"Could not train the graph models or write {args.out.as_posix()}: {type(error).__name__}.")
    print(f"{len(result)} clinics -> {args.out.as_posix()}, run block -> {run_path(args.out).as_posix()}")


if __name__ == "__main__":
    main()
