"""Flat-feature readmission baseline: one model per clinic on features joined into one row per admission.

Owner: M8. What it must do, and the acceptance tests that check it, are in docs/tasks/M8.md.
"""

from pathlib import Path

import numpy as np

from src.core.schemas import TenantID


def build_features(cohort: dict[str, list[dict]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """One clinic's feature matrix, 0/1 readmitted_30d labels and patient_id, one row per admission.

    A row's features use only what is known at that admission's discharge.
    """
    raise NotImplementedError("M8: see docs/tasks/M8.md")


def split_by_patient(
    patient_ids: list[str], seed: int, test_share: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the train side and the test side; no patient is on both."""
    raise NotImplementedError("M8: see docs/tasks/M8.md")


def auroc(y_true, scores) -> float:
    """Area under the ROC curve by ranks, ties counted half; ValueError when only one class is present."""
    raise NotImplementedError("M8: see docs/tasks/M8.md")


def f1(y_true, scores, threshold: float = 0.5) -> float:
    """F1 of calling every score of at least threshold positive; 0.0 when nothing is to find or found."""
    raise NotImplementedError("M8: see docs/tasks/M8.md")


def run_flat_readmission(cohorts: dict[TenantID, dict[str, list[dict]]], out_dir: Path, seed: int) -> dict:
    """Trains and scores one model per clinic; writes out_dir / "readmission_flat.json", returns the same."""
    raise NotImplementedError("M8: see docs/tasks/M8.md")
