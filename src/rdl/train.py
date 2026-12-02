"""Trains the per-clinic readmission models and scores them beside the flat-feature baseline.

Same rows, split by patient, threshold and metrics as eval/baselines/flat_readmission.py, so the two result
files can be read side by side. Each clinic is trained on its own rows only, on the CPU and from its own seed.
"""

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.rdl.graph import Row, Rows, build_graph, tenant_of
from src.rdl.model import HIGH_RISK, ReadmissionGNN, TrainedModel

RESULT_NAME = "rdl_graph.json"
TEST_SHARE = 0.25
EPOCHS = 100
LEARNING_RATE = 0.005
WEIGHT_DECAY = 0.001

# Row indices of the train and the test side, from each row's patient id and the seed.
Split = Callable[[list[str], int], tuple[Sequence[int], Sequence[int]]]


def train_tenant(rows: Rows, seed: int) -> TrainedModel:
    """The clinic's model, trained on all its labelled admissions; ValueError when they hold one class."""
    labelled = [row for row in rows["admissions"] if row["readmitted_30d"] is not None]
    return _fit(tenant_of(rows), rows, labelled, seed)


def run_rdl(cohorts: Mapping[str, Rows], out_dir: Path, seed: int, split: Split | None = None) -> dict:
    """Trains and scores one model per clinic; writes out_dir / "rdl_graph.json" and returns the same.

    `split` defaults to the baseline's split_by_patient.
    """
    if split is None:
        from eval.baselines.flat_readmission import split_by_patient as split
    result = {tenant: _entry(tenant, rows, seed, split) for tenant, rows in cohorts.items()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (out_dir / RESULT_NAME).write_text(text, encoding="utf-8", newline="\n")
    return result


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Share of (positive, negative) pairs ranked right, ties counted half; both classes must be present."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive, negative = scores[labels == 1][:, None], scores[labels == 0]
    return float(np.mean((positive > negative) + 0.5 * (positive == negative)))


def f1(labels: Sequence[int], scores: Sequence[float]) -> float:
    """F1 of calling every score of at least the threshold positive; 0.0 when nothing is to find or found."""
    labels, called = np.asarray(labels) == 1, np.asarray(scores) >= HIGH_RISK
    found = labels.sum() + called.sum()
    return float(2 * (labels & called).sum() / found) if found else 0.0


def _entry(tenant: str, rows: Rows, seed: int, split: Split) -> dict:
    """One clinic's scores on its test patients, with the keys of the baseline's file."""
    if tenant_of(rows) != tenant:
        raise ValueError("A cohort must hold the rows of the clinic it is given for.")
    admissions = rows["admissions"]
    if any(not isinstance(row["readmitted_30d"], bool) for row in admissions):
        raise ValueError("Every admission of a cohort needs readmitted_30d to be true or false.")
    train, test = _checked_split([row["patient_id"] for row in admissions], seed, split)
    train_rows, test_rows = [admissions[i] for i in train], [admissions[i] for i in test]
    labels = _labels(test_rows)
    scores = None
    if len(set(_labels(train_rows))) == 2:
        with _reproducible(seed):
            scores = _fit(tenant, rows, train_rows, seed).scores(rows, test_rows)
    return {
        **_scored(labels, scores),
        "f1_all_positive": f1(labels, [1.0] * len(labels)),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_test_pos": sum(labels),
        "positive_rate": sum(labels) / len(labels),
        "seed": seed,
        "test_share": TEST_SHARE,
        "data": "synthetic",
        "note": _note(labels, scores),
    }


def _scored(labels: list[int], scores: list[float] | None) -> dict:
    """AUROC and F1, null where the rows cannot give one."""
    if scores is None:
        return {"auroc": None, "f1": None}
    return {"auroc": auroc(labels, scores) if len(set(labels)) == 2 else None, "f1": f1(labels, scores)}


def _note(labels: list[int], scores: list[float] | None) -> str:
    if scores is None:
        return "no model: the train rows hold one class only"
    return "" if len(set(labels)) == 2 else "no AUROC: the test rows hold one class only"


def _checked_split(patient_ids: list[str], seed: int, split: Split) -> tuple[list[int], list[int]]:
    """The split's row indices; ValueError unless each row is on one side and no patient on both."""
    train, test = ([int(i) for i in side] for side in split(patient_ids, seed))
    if sorted([*train, *test]) != list(range(len(patient_ids))) or not train or not test:
        raise ValueError("The split must put every admission on exactly one side and fill both.")
    if {patient_ids[i] for i in train} & {patient_ids[i] for i in test}:
        raise ValueError("The split puts a patient on both sides.")
    return train, test


def _labels(admissions: Sequence[Row]) -> list[int]:
    return [int(row["readmitted_30d"]) for row in admissions]


def _fit(tenant: str, rows: Rows, admissions: Sequence[Row], seed: int) -> TrainedModel:
    """A network trained on the admissions, the rarer class weighted up by their own label counts."""
    labels = _labels(admissions)
    positives = sum(labels)
    if not 0 < positives < len(labels):
        raise ValueError("Training needs admissions with and without a readmission.")
    graph, target = build_graph(rows, admissions), torch.tensor(labels, dtype=torch.float32)
    weight = torch.tensor((len(labels) - positives) / positives)
    with _reproducible(seed):
        net = ReadmissionGNN()
        loss_of = nn.BCEWithLogitsLoss(pos_weight=weight)
        optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        for _ in range(EPOCHS):
            optimizer.zero_grad()
            loss_of(net(graph), target).backward()
            optimizer.step()
    return TrainedModel(tenant, seed, net)


@contextmanager
def _reproducible(seed: int) -> Iterator[None]:
    """Seeds torch and keeps it to one thread, then puts its random state and threads back.

    One thread, because sums split over threads can differ in their last digits from run to run.
    """
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)
