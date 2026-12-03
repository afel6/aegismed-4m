"""Flat-feature readmission baseline: one model per clinic on features joined into one row per admission.

Owner: M8. What it must do, and the acceptance tests that check it, are in
docs/tasks/M8.md. Each row uses only its own patient's rows known at that admission's discharge; no label and
nothing that names a patient is a feature, and no statistic is taken over the cohort.
"""

import json
import math
import zlib
from datetime import date
from pathlib import Path

import numpy as np

from src.core.constants import BIOMARKER_UNITS, SCHEMA_COLUMNS, TENANTS
from src.core.schemas import TenantID

RESULT_NAME = "readmission_flat.json"
TEST_SHARE = 0.25
THRESHOLD = 0.5
MIN_PATIENTS = 2

BIOMARKERS = tuple(BIOMARKER_UNITS)
SEXES = ("F", "M")
CODE_BUCKETS = 16
DAYS_PER_YEAR = 365.25

# Logistic regression by full-batch gradient descent on train rows scaled by train statistics.
EPOCHS = 500
LEARNING_RATE = 0.1
L2_PENALTY = 0.001
INIT_SCALE = 0.01

Row = dict
Cohort = dict[str, list[Row]]


def build_features(cohort: Cohort) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """One clinic's feature matrix, 0/1 readmitted_30d labels and patient_id, one row per admission.

    A row's features use only what is known at that admission's discharge.
    """
    _tenant_of(cohort)
    admissions = cohort.get("admissions", [])
    if not admissions:
        raise ValueError("A cohort needs at least one admission.")
    patients = {row["patient_id"]: row for row in cohort.get("patients", []) if row["patient_id"] is not None}
    tables = ("admissions", "lab_panels", "prescriptions")
    stays, labs, drugs = (_by_patient(cohort.get(table, [])) for table in tables)
    rows = []
    for stay in admissions:
        patient_id = stay["patient_id"]
        earlier, known_labs, known_drugs = _known_at_discharge(
            stay, stays.get(patient_id, []), labs.get(patient_id, []), drugs.get(patient_id, [])
        )
        rows.append(_features(stay, patients.get(patient_id), earlier, known_labs, known_drugs))
    labels = np.array([_label(stay) for stay in admissions], dtype=np.int64)
    return np.array(rows, dtype=np.float64), labels, [stay["patient_id"] for stay in admissions]


def split_by_patient(
    patient_ids: list[str], seed: int, test_share: float = TEST_SHARE
) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the train side and the test side; no patient is on both."""
    unique = sorted(set(patient_ids))
    count = len(unique)
    if count < MIN_PATIENTS:
        raise ValueError("A split by patient needs at least 2 patients.")
    test_count = min(max(round(test_share * count), 1), count - 1)
    chosen = np.random.default_rng(seed).permutation(count)[:test_count]
    test_patients = {unique[int(i)] for i in chosen}
    on_test = np.array([patient in test_patients for patient in patient_ids], dtype=bool)
    return np.flatnonzero(~on_test), np.flatnonzero(on_test)


def auroc(y_true, scores) -> float:
    """Area under the ROC curve by ranks, ties counted half; ValueError when only one class is present."""
    labels, values = _checked(y_true, scores)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC needs rows of both classes.")
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    average_rank = np.cumsum(counts) - (counts - 1) / 2  # 1-based, ties share their mean rank
    rank_sum = float(average_rank[inverse][labels == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def f1(y_true, scores, threshold: float = THRESHOLD) -> float:
    """F1 of calling every score of at least threshold positive; 0.0 when nothing is to find or found."""
    labels, values = _checked(y_true, scores)
    actual, called = labels == 1, values >= threshold
    hits = int((actual & called).sum())
    denominator = int(actual.sum()) + int(called.sum())
    return 2 * hits / denominator if denominator else 0.0


def run_flat_readmission(cohorts: dict[TenantID, Cohort], out_dir: Path, seed: int) -> dict:
    """Trains and scores one model per clinic; writes out_dir / "readmission_flat.json", returns the same."""
    result = {tenant: _entry(tenant, cohort, seed) for tenant, cohort in cohorts.items()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (out_dir / RESULT_NAME).write_text(text, encoding="utf-8", newline="\n")
    return result


def _entry(tenant: str, cohort: Cohort, seed: int) -> dict:
    """One clinic's scores on its own test patients; nothing of another clinic reaches it."""
    if _tenant_of(cohort) != tenant:
        raise ValueError("A cohort must hold the rows of the clinic it is given for.")
    features, labels, patient_ids = build_features(cohort)
    train, test = split_by_patient(patient_ids, seed)
    test_labels = labels[test]
    n_test_pos = int(test_labels.sum())
    scores, note = None, "no model: the train rows hold one class only"
    if len(set(labels[train].tolist())) == 2:
        rng = np.random.default_rng(seed)
        scores = _fit_and_score(features[train], labels[train], features[test], rng)
        both = len(set(test_labels.tolist())) == 2
        note = "" if both else "no AUROC: the test rows hold one class only"
    return {
        "auroc": auroc(test_labels, scores) if scores is not None and not note else None,
        "f1": f1(test_labels, scores, THRESHOLD) if scores is not None else None,
        "f1_all_positive": _all_positive_f1(len(test), n_test_pos),
        "n_train": len(train),
        "n_test": len(test),
        "n_test_pos": n_test_pos,
        "positive_rate": n_test_pos / len(test),
        "seed": seed,
        "test_share": TEST_SHARE,
        "data": "synthetic",
        "note": note,
    }


def _all_positive_f1(n_test: int, n_test_pos: int) -> float:
    """F1 of calling every test row positive: 2P / (N + P)."""
    return 2 * n_test_pos / (n_test + n_test_pos)


def _fit_and_score(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Weighted logistic regression fitted on the train rows only; probabilities of the test rows."""
    mean = x_train.mean(axis=0)
    spread = x_train.std(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    x_train, x_test = (x_train - mean) / spread, (x_test - mean) / spread
    positives = int(y_train.sum())
    weight = np.where(y_train == 1, (len(y_train) - positives) / positives, 1.0)
    coef = rng.normal(0.0, INIT_SCALE, x_train.shape[1])
    bias = 0.0
    total = weight.sum()
    for _ in range(EPOCHS):
        error = weight * (_sigmoid(x_train @ coef + bias) - y_train) / total
        coef = coef - LEARNING_RATE * (x_train.T @ error + L2_PENALTY * coef)
        bias = bias - LEARNING_RATE * float(error.sum())
    return _sigmoid(x_test @ coef + bias)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # no overflow for large |z|


def _checked(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    """Labels and scores as arrays; ValueError on unequal lengths, a non-finite score or a label not 0/1."""
    labels = np.ravel(np.asarray(y_true, dtype=np.float64))
    values = np.ravel(np.asarray(scores, dtype=np.float64))
    if labels.shape != values.shape:
        raise ValueError("Labels and scores must have the same length.")
    if not np.isfinite(values).all():
        raise ValueError("Every score must be a finite number.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Every label must be 0 or 1.")
    return labels.astype(np.int64), values


def _tenant_of(cohort: Cohort) -> str:
    """The one tenant of all rows; ValueError for rows of two tenants, of no tenant, or no rows."""
    tenants = {row["tenant_id"] for table in SCHEMA_COLUMNS for row in cohort.get(table, [])}
    if len(tenants) != 1 or not tenants <= set(TENANTS):
        raise ValueError("The rows must all belong to one clinic.")
    return tenants.pop()


def _label(stay: Row) -> int:
    value = stay["readmitted_30d"]
    if value not in (True, False):  # bools and 0/1
        raise ValueError("Every admission needs readmitted_30d to be true or false.")
    return int(value)


def _by_patient(table: list[Row]) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = {}
    for row in table:
        if row["patient_id"] is not None:
            groups.setdefault(row["patient_id"], []).append(row)
    return groups


def _known_at_discharge(
    stay: Row, stays: list[Row], labs: list[Row], drugs: list[Row]
) -> tuple[list[Row], list[Row], list[Row]]:
    """The patient's earlier stays, labs and prescriptions known at this stay's discharge.

    An earlier stay was admitted strictly before this one and discharged on or before this discharge. A lab or
    prescription is dated on or before the discharge and belongs to no stay, this one or an earlier one. A row
    with no date is not known, and at an unknown discharge date no dated row is.
    """
    admit, cutoff = stay["admit_date"], stay["discharge_date"]
    if cutoff is None:
        return [], [], []
    earlier = [
        other
        for other in stays
        if None not in (admit, other["admit_date"], other["discharge_date"])
        and other["admit_date"] < admit
        and other["discharge_date"] <= cutoff
    ]
    stay_ids = {None, stay["admission_id"], *(other["admission_id"] for other in earlier)}

    def known(table: list[Row], day: str, key: str) -> list[Row]:
        dated = [
            r for r in table if r[day] is not None and r[day] <= cutoff and r["admission_id"] in stay_ids
        ]
        return sorted(dated, key=lambda r: (r[day], str(r[key])))

    return earlier, known(labs, "taken_at", "panel_id"), known(drugs, "start_date", "rx_id")


def _features(stay: Row, patient: Row | None, earlier: list[Row], labs: list[Row], drugs: list[Row]) -> list:
    """Age, sex, stay length, earlier stays, diagnosis buckets, latest biomarkers and prescriptions."""
    cutoff = stay["discharge_date"]
    birth = patient["birth_date"] if patient else None
    age = _years_between(birth, cutoff)
    sex = (patient["sex"] if patient else None) or ""
    admit = stay["admit_date"]
    stay_days = (cutoff - admit).days if admit is not None and cutoff is not None else None
    return [
        *_with_flag(age),
        *(float(sex[:1].upper() == letter) for letter in SEXES),
        float(sex[:1].upper() not in SEXES),
        *_with_flag(stay_days),
        float(len(earlier)),
        *_buckets(stay["diagnosis_code"]),
        float(not stay["diagnosis_code"]),
        *(value for name in BIOMARKERS for value in _with_flag(_latest_value(labs, name))),
        float(len(drugs)),
    ]


def _with_flag(value: float | None) -> tuple[float, float]:
    """The value and 0.0, or the constant 0.0 and a missing flag of 1.0."""
    return (float(value), 0.0) if value is not None else (0.0, 1.0)


def _latest_value(labs: list[Row], name: str) -> float | None:
    """The last finite value of one biomarker; `labs` are in order of time."""
    values = [
        lab["value"]
        for lab in labs
        if lab["test_name"] == name and isinstance(lab["value"], int | float) and math.isfinite(lab["value"])
    ]
    return values[-1] if values else None


def _buckets(code: str | None) -> list[float]:
    """One-hot bucket of the diagnosis code by crc32, the same in every process; all zeros for no code."""
    chosen = zlib.crc32(code.encode("utf-8")) % CODE_BUCKETS if code else None
    return [float(position == chosen) for position in range(CODE_BUCKETS)]


def _years_between(start: date | None, end: date | None) -> float | None:
    return (end - start).days / DAYS_PER_YEAR if start is not None and end is not None else None
