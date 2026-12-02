"""Acceptance tests for M8: the flat-feature readmission baseline and the benchmark runner.

The task card is docs/tasks/M8.md. Every test is a strict xfail while tests/acceptance/pending/M8 exists.
"""

import inspect
import json
import os
import random
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

import eval.baselines.flat_readmission as flat
import eval.run_all_benchmarks as runner
import src.data.load_ehr_data as ehr
from eval.baselines.flat_readmission import auroc, build_features, f1, run_flat_readmission, split_by_patient
from eval.run_all_benchmarks import main, run_benchmarks, write_report_tables
from src.core.constants import BIOMARKER_UNITS, SCHEMA_COLUMNS, TENANT_PREFIX

pytestmark = pytest.mark.member("M8")

REPO_ROOT = Path(__file__).resolve().parents[2]
NEW_PROCESS_TIMEOUT_S = 300
NEW_PROCESS_SCRIPT = (
    "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
    "from test_m8_readmission import SEED, _cohorts, run_flat_readmission; "
    "run_flat_readmission(_cohorts(), Path(sys.argv[2]), SEED)"
)

SEED = 42
OTHER_SEED = 7
TEST_SHARE = 0.25
THRESHOLD = 0.5
N_PATIENTS = 120
RESULT_NAME = "readmission_flat.json"
ENTRY_KEYS = {
    "auroc",
    "f1",
    "f1_all_positive",
    "n_train",
    "n_test",
    "n_test_pos",
    "positive_rate",
    "seed",
    "test_share",
    "data",
    "note",
}
# Mean lab value in an ordinary stay and in a sicker one.
LAB_MEANS = {
    "Hemoglobin": (14.0, 10.5),
    "WBC": (7.0, 11.5),
    "Glucose": (95.0, 160.0),
    "Creatinine": (1.0, 2.0),
    "HbA1c": (5.4, 8.0),
}
# Contents of a result file that hold no usable result.
UNUSABLE_FILES = [
    b'{"faithfulness": 0.8',
    b'{"faithfulness": NaN}',
    b'{"faithfulness": 0.8, "answer_relevancy": -Infinity}',
    b"[0.8]",
    b"0.8",
    b"{}",
    b'{"faithfulness": "\xff"}',
    b"",
]


def _row(table, tenant, **values):
    return {**dict.fromkeys(SCHEMA_COLUMNS[table]), "tenant_id": tenant, **values}


def _patient(tenant, number, birth_date=date(1950, 6, 15), sex="F"):
    return _row(
        "patients",
        tenant,
        patient_id=f"{TENANT_PREFIX[tenant]}-{number:04d}",
        full_name=f"Synthetic patient {number}",
        national_id=f"{10000000000 + number}",
        birth_date=birth_date,
        sex=sex,
        phone=f"+90 {number:010d}",
    )


def _stay(tenant, stay_id, patient_id, admit, discharge, code="J18.9", readmitted=False):
    return _row(
        "admissions",
        tenant,
        admission_id=stay_id,
        patient_id=patient_id,
        admit_date=admit,
        discharge_date=discharge,
        diagnosis_code=code,
        diagnosis=f"Diagnosis {code}",
        readmitted_30d=readmitted,
    )


def _lab(tenant, panel_id, patient_id, stay_id, taken_at, test_name, value):
    return _row(
        "lab_panels",
        tenant,
        panel_id=panel_id,
        patient_id=patient_id,
        admission_id=stay_id,
        taken_at=taken_at,
        test_name=test_name,
        value=value,
        unit=BIOMARKER_UNITS[test_name],
    )


def _prescription(tenant, rx_id, patient_id, stay_id, start_date, drug="Metformin"):
    return _row(
        "prescriptions",
        tenant,
        rx_id=rx_id,
        patient_id=patient_id,
        admission_id=stay_id,
        drug=drug,
        dose="500 mg",
        start_date=start_date,
    )


def _cohort(tenant, n_patients=N_PATIENTS, reverse=False):
    """One clinic's tables: every patient has one readmitted stay and one other, so that each side of every
    split by patient holds both classes.

    One of the two stays, at random the first or the second, is the sicker one: worse labs, other diagnosis
    codes, a longer stay. It is the readmitted one, for every eighth patient the other stay is, and `reverse`
    turns that around for the whole clinic.
    """
    prefix = TENANT_PREFIX[tenant]
    rng = random.Random(f"{tenant} {n_patients}")
    tables = {table: [] for table in SCHEMA_COLUMNS}
    for number in range(1, n_patients + 1):
        birth_date = date(1935, 1, 1) + timedelta(days=rng.randrange(18000))
        patient = _patient(tenant, number, birth_date, rng.choice("FM"))
        patient_id = patient["patient_id"]
        tables["patients"].append(patient)
        sicker_stay = rng.randrange(2)
        admit = date(2024, 1, 1) + timedelta(days=rng.randrange(200))
        for stay in range(2):
            sicker = stay == sicker_stay
            stay_id = f"{prefix}-ADM-{number:04d}-{stay}"
            discharge = admit + timedelta(days=rng.randint(5, 14) if sicker else rng.randint(1, 8))
            codes = ["I50.9", "N18.4"] if sicker == (rng.random() < 0.9) else ["J18.9", "S72.0"]
            readmitted = sicker ^ (number % 8 == 0) ^ reverse
            tables["admissions"].append(
                _stay(tenant, stay_id, patient_id, admit, discharge, rng.choice(codes), readmitted)
            )
            for test_name, means in LAB_MEANS.items():
                if rng.random() < 0.8:
                    value = round(rng.gauss(means[sicker], 0.7 * abs(means[1] - means[0])), 3)
                    panel_id = f"{stay_id}-{test_name}"
                    tables["lab_panels"].append(
                        _lab(tenant, panel_id, patient_id, stay_id, admit, test_name, value)
                    )
            tables["prescriptions"].append(_prescription(tenant, f"{stay_id}-RX", patient_id, stay_id, admit))
            admit = discharge + timedelta(days=rng.randint(60, 200))
    return tables


def _cohorts():
    """Both clinics' tables; what the sicker stay means for readmission is the other way round in Clinic_B."""
    return {"Clinic_A": _cohort("Clinic_A"), "Clinic_B": _cohort("Clinic_B", reverse=True)}


def _relabelled(cohort, label):
    """The cohort with readmitted_30d of each admission set to label(admission)."""
    return {
        **cohort,
        "admissions": [{**row, "readmitted_30d": bool(label(row))} for row in cohort["admissions"]],
    }


def _renamed(cohort):
    """The cohort with other patient ids (in the opposite order), names, national ids and phone numbers."""

    def new_id(patient_id):
        return f"{patient_id[:2]}{9999 - int(patient_id[2:]):04d}"

    personal = {"full_name": "Someone else", "national_id": "99999999990", "phone": "none"}
    return {
        table: [
            {**row, "patient_id": new_id(row["patient_id"]), **(personal if table == "patients" else {})}
            for row in rows
        ]
        for table, rows in cohort.items()
    }


def _split(cohort, seed):
    """Labels, train rows, test rows and test patients of one clinic, from the functions under test."""
    _, labels, patient_ids = build_features(cohort)
    train, test = split_by_patient(patient_ids, seed)
    return labels, train, test, {patient_ids[i] for i in test}


def _check_counts(entry, n_train, n_test, n_test_pos):
    """Counts, share and all-positive F1 of one clinic's entry are those of its test rows."""
    assert (entry["n_train"], entry["n_test"], entry["n_test_pos"]) == (n_train, n_test, n_test_pos)
    assert entry["positive_rate"] == pytest.approx(n_test_pos / n_test)
    assert entry["f1_all_positive"] == pytest.approx(2 * n_test_pos / (n_test + n_test_pos))


def _recorder(function, calls):
    """The function, which also keeps the labels, scores, threshold and return value of each call."""
    signature = inspect.signature(function)

    def recorded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        labels, scores = (np.ravel(bound.arguments[name]).tolist() for name in ("y_true", "scores"))
        value = function(*args, **kwargs)
        calls.append((labels, scores, bound.arguments.get("threshold", THRESHOLD), value))
        return value

    return recorded


def _recorded_run(monkeypatch, cohorts, out_dir, seed):
    """The run's result, and the calls it made of the module's own f1 and auroc."""
    calls = {"f1": [], "auroc": []}
    with monkeypatch.context() as patch:
        for name in calls:
            patch.setattr(flat, name, _recorder(getattr(flat, name), calls[name]))
        return run_flat_readmission(cohorts, out_dir, seed), calls


def _check_own_functions(entry, calls, test_labels):
    """f1 and auroc are what the module's own functions returned for the test labels and one set of scores."""

    def scored(name):
        return [
            (scores, value)
            for labels, scores, threshold, value in calls[name]
            if (labels, threshold) == (test_labels, THRESHOLD)
            and all(0 <= score <= 1 for score in scores)
            and not set(scores) <= {0, 1}
        ]

    assert any(
        f1_scores == auroc_scores and (f1_value, auroc_value) == (entry["f1"], entry["auroc"])
        for f1_scores, f1_value in scored("f1")
        for auroc_scores, auroc_value in scored("auroc")
    ), "f1 and auroc come from the module's own functions, called with the scores of the test rows"


def _check_f1_pair(f1_score, turned_f1, n_test, n_test_pos):
    """Both F1 values come from one set of rows called positive: turning the test labels around leaves it."""
    called = (f1_score * n_test_pos + turned_f1 * (n_test - n_test_pos)) / (2 - f1_score - turned_f1)
    hits = f1_score * (called + n_test_pos) / 2
    assert called == pytest.approx(round(called), abs=1e-6)
    assert hits == pytest.approx(round(hits), abs=1e-6)
    assert 0 < round(called) < n_test
    assert 0 <= round(hits) <= min(round(called), n_test_pos)


def _no_constant(text):
    raise AssertionError(f"{text} is no JSON number")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_no_constant)


def _section(path, name):
    """The non-blank lines below the heading `## <name>`, up to the next heading."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"## {name}") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return [line.strip() for line in lines[start:end] if line.strip()]


def _table(path, name):
    """The cells of the markdown table in a section: its header row, then its body rows."""
    header, separator, *body = _section(path, name)
    assert "-" in separator and set(separator) <= set("|-: "), separator
    rows = [header, *body]
    assert all(row.startswith("|") and row.endswith("|") for row in rows), rows
    return [[cell.strip() for cell in row[1:-1].split("|")] for row in rows]


def test_split_keeps_every_patient_on_one_side():
    patients = [f"A-{number:04d}" for number in range(1, 41)]
    ids = [patient for patient in patients for _ in range(3)]

    train, test = split_by_patient(ids, SEED)

    assert sorted([*train.tolist(), *test.tolist()]) == list(range(len(ids)))
    test_patients = {ids[i] for i in test}
    assert test_patients.isdisjoint({ids[i] for i in train})
    assert len(test_patients) == 10, "a quarter of the patients by default"
    for share, n_test in ((0.5, 20), (0.22, 9), (0.21, 8)):  # 8.8 and 8.4 patients are rounded
        assert len({ids[i] for i in split_by_patient(ids, SEED, share)[1]}) == n_test, share

    # The same patients are in test whatever the order of the rows and however many each patient has.
    other_rows = [*ids, *patients[:15] * 4]
    random.Random(1).shuffle(other_rows)
    assert {other_rows[i] for i in split_by_patient(other_rows, SEED)[1]} == test_patients
    other_seeds = [frozenset(ids[i] for i in split_by_patient(ids, seed)[1]) for seed in range(5)]
    assert len(set(other_seeds)) > 1, "the seed picks the test patients"

    for share in (0.01, 0.99):
        sides = split_by_patient(["A-0001", "A-0002", "A-0003", "A-0003"], SEED, share)
        assert all(len(side) > 0 for side in sides), share
    for too_few in ([], ["A-0001"], ["A-0001"] * 3):
        with pytest.raises(ValueError):
            split_by_patient(too_few, SEED)


def test_rows_follow_admissions_and_no_label_or_identity_is_a_feature():
    cohort = _cohort("Clinic_A")
    first_id = cohort["patients"][0]["patient_id"]
    sparse = _patient("Clinic_A", 901, birth_date=None, sex=None)
    cohort = {
        **cohort,
        "patients": [*cohort["patients"], sparse],
        "admissions": [
            *cohort["admissions"],
            _stay("Clinic_A", "A-ADM-SPARSE", sparse["patient_id"], None, date(2025, 3, 1), code=None),
        ],
    }
    admissions = cohort["admissions"]

    X, y, patient_ids = build_features(cohort)

    assert X.ndim == 2 and X.shape[0] == len(admissions) and X.shape[1] > 0
    assert np.isfinite(X).all(), "a missing value still gives a number"
    assert y.tolist() == [int(row["readmitted_30d"]) for row in admissions]
    assert list(patient_ids) == [row["patient_id"] for row in admissions]

    # No admission's label reaches any row: not its own, an earlier one's or a rate over the cohort.
    labellings = [
        lambda row: not row["readmitted_30d"],
        lambda row: False,
        lambda row: row["readmitted_30d"] or row["patient_id"] == first_id,
    ]
    for label in labellings:
        relabelled = _relabelled(cohort, label)
        X_other, y_other, _ = build_features(relabelled)
        assert np.array_equal(X_other, X)
        assert y_other.tolist() == [int(row["readmitted_30d"]) for row in relabelled["admissions"]]

    assert np.array_equal(build_features(_renamed(cohort))[0], X), "nothing that names a patient is a feature"


def _rows_after_discharge(tenant, patient_id):
    """Rows that change nothing for patient_id's stay A-THIS, discharged on 10 March 2025: later stays and an
    overlapping one, labs and prescriptions after the discharge, and another patient.
    """
    after_discharge = [date(2025, 3, 11), date(2025, 4, 1)]
    return {
        "patients": [_patient(tenant, 2, date(1930, 1, 1), "M")],
        "admissions": [
            # Readmitted on the day of discharge (also for one day), later, and still in at the discharge.
            _stay(tenant, "A-SAME-DAY", patient_id, date(2025, 3, 10), date(2025, 3, 20), "N18.4"),
            _stay(tenant, "A-ONE-DAY", patient_id, date(2025, 3, 10), date(2025, 3, 10), "N18.4"),
            _stay(tenant, "A-LATER", patient_id, date(2025, 6, 1), date(2025, 6, 5), "C34.1", True),
            _stay(tenant, "A-OVERLAP", patient_id, date(2025, 2, 25), date(2025, 3, 15), "K35.8"),
            # Another patient: no row may change through a vocabulary or a statistic over the cohort.
            _stay(tenant, "A-OTHER", "A-0002", date(2024, 1, 1), date(2024, 2, 20), "E11.9", True),
        ],
        "lab_panels": [
            _lab(tenant, "A-L4", patient_id, "A-SAME-DAY", date(2025, 3, 10), "HbA1c", 9.9),
            _lab(tenant, "A-L8", patient_id, "A-ONE-DAY", date(2025, 3, 10), "HbA1c", 9.9),
            _lab(tenant, "A-L5", patient_id, "A-OVERLAP", date(2025, 3, 5), "Hemoglobin", 7.0),
            _lab(tenant, "A-L6", "A-0002", "A-OTHER", date(2024, 1, 2), "HbA1c", 13.0),
            _lab(tenant, "A-L7", "A-0002", "A-OTHER", date(2024, 1, 2), "Hemoglobin", 6.0),
            *[
                _lab(tenant, f"A-{stay}-{day}-{test}", patient_id, stay, day, test, 50.0)
                for stay in ("A-THIS", None)
                for day in after_discharge
                for test in BIOMARKER_UNITS
            ],
        ],
        "prescriptions": [
            _prescription(tenant, "A-RX2", patient_id, "A-SAME-DAY", date(2025, 3, 10), "Furosemide"),
            *[
                _prescription(tenant, f"A-{stay}-{day}-RX", patient_id, stay, day, "Morphine")
                for stay in ("A-THIS", None)
                for day in after_discharge
            ],
        ],
    }


def test_features_use_only_what_is_known_at_discharge():
    tenant, patient_id = "Clinic_A", "A-0001"
    this_stay = _stay(tenant, "A-THIS", patient_id, date(2025, 3, 1), date(2025, 3, 10), "I50.9", True)
    earlier = _stay(tenant, "A-EARLIER", patient_id, date(2025, 1, 1), date(2025, 1, 5), "J18.9")
    base = {
        "patients": [_patient(tenant, 1)],
        "admissions": [this_stay, earlier],
        "lab_panels": [
            _lab(tenant, "A-L1", patient_id, "A-THIS", date(2025, 3, 2), "Creatinine", 1.4),
            _lab(tenant, "A-L2", patient_id, "A-EARLIER", date(2025, 1, 2), "Glucose", 110.0),
            _lab(tenant, "A-L3", patient_id, None, date(2025, 2, 1), "WBC", 8.5),
        ],
        "prescriptions": [_prescription(tenant, "A-RX1", patient_id, "A-THIS", date(2025, 3, 3))],
    }
    later = _rows_after_discharge(tenant, patient_id)

    X, _, _ = build_features(base)
    X_later, _, _ = build_features({table: [*base[table], *later[table]] for table in base})

    assert X_later.shape[1] == X.shape[1], "the columns are fixed"
    assert np.array_equal(X_later[: len(X)], X)


def test_auroc_counts_ties_half_and_needs_both_classes():
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.4, 0.8]) == pytest.approx(0.875)
    assert auroc([1, 0, 1, 0], [0.8, 0.4, 0.4, 0.1]) == pytest.approx(0.875)
    assert auroc([1, 0, 1, 0, 1], [0.9, 0.9, 0.3, 0.3, 0.3]) == pytest.approx(2.5 / 6)
    assert auroc([0, 1, 0, 1, 1], [0.5] * 5) == pytest.approx(0.5)
    assert auroc(np.array([0, 1, 0, 1]), np.array([0.2, 0.7, 0.3, 0.9])) == pytest.approx(1.0)
    assert auroc([1, 1, 0], [0.1, 0.2, 0.3]) == pytest.approx(0.0)

    for labels in ([1, 1], [0, 0]):
        with pytest.raises(ValueError):
            auroc(labels, [0.2, 0.8])
    for scores in ([0.2], [0.1, 0.2, 0.3], [0.2, float("nan")], [0.2, float("inf")]):
        with pytest.raises(ValueError):
            auroc([0, 1], scores)


def test_f1_by_hand():
    labels, scores = [1, 1, 0, 0, 1], [0.9, 0.2, 0.8, 0.1, 0.5]
    assert f1(labels, scores) == pytest.approx(4 / 6), "a score equal to the threshold is positive"
    assert f1(labels, scores, threshold=0.85) == pytest.approx(0.5)
    assert f1(np.array(labels), np.array(scores), 0.0) == pytest.approx(6 / 8)

    assert f1([0, 0], [0.1, 0.2]) == 0.0, "nothing to find and nothing found"
    assert f1([1, 0], [0.1, 0.2]) == 0.0
    assert f1([0, 0], [0.9, 0.2]) == 0.0

    for bad_scores in ([0.9], [0.9, 0.1, 0.1], [0.9, float("nan")], [0.9, float("-inf")]):
        with pytest.raises(ValueError):
            f1([1, 0], bad_scores)


def test_clinics_never_mix(tmp_path):
    cohort_a, big_b = _cohort("Clinic_A"), _cohort("Clinic_B", 3 * N_PATIENTS, reverse=True)
    one_class_b = _relabelled(big_b, lambda row: False)
    alone = run_flat_readmission({"Clinic_A": cohort_a}, tmp_path, SEED)
    assert set(alone) == {"Clinic_A"}

    together = [
        {"Clinic_A": cohort_a, "Clinic_B": _cohort("Clinic_B", 20)},
        {"Clinic_A": cohort_a, "Clinic_B": big_b},
        {"Clinic_B": big_b, "Clinic_A": cohort_a},
        {"Clinic_B": one_class_b, "Clinic_A": cohort_a},
    ]
    for cohorts in together:
        result = run_flat_readmission(cohorts, tmp_path, SEED)
        assert result["Clinic_A"] == alone["Clinic_A"]
    # Clinic_B of the last run has one class only: its scores are null, with a note.
    assert (result["Clinic_B"]["auroc"], result["Clinic_B"]["f1"]) == (None, None)
    assert result["Clinic_B"]["note"].strip()

    # A cohort is one clinic's: rows of two tenants, of no tenant, or no rows at all are refused.
    refused = [{table: [] for table in SCHEMA_COLUMNS}]
    refused.append({table: [{**row, "tenant_id": None} for row in rows] for table, rows in cohort_a.items()})
    for table in SCHEMA_COLUMNS:
        refused.append({**cohort_a, table: [*cohort_a[table], big_b[table][0]]})
        refused.append({**cohort_a, table: [{**cohort_a[table][0], "tenant_id": None}, *cohort_a[table][1:]]})
    for cohort in refused:
        with pytest.raises(ValueError):
            build_features(cohort)
    for cohort in (refused[2], _cohort("Clinic_A", n_patients=1)):
        with pytest.raises(ValueError):
            run_flat_readmission({"Clinic_A": cohort}, tmp_path, SEED)


def test_same_seed_gives_the_same_file(tmp_path):
    for run in ("first", "second"):
        run_flat_readmission(_cohorts(), tmp_path / run, SEED)
    for hash_seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-c", NEW_PROCESS_SCRIPT, str(Path(__file__).parent), str(tmp_path / hash_seed)],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            timeout=NEW_PROCESS_TIMEOUT_S,
        )
        assert result.returncode == 0, result.stderr

    written = {run: (tmp_path / run / RESULT_NAME).read_bytes() for run in ("first", "second", "1", "2")}
    assert set(written.values()) == {written["first"]}, "also in new processes with other hash seeds"


def test_run_scores_the_test_patients_and_writes_the_file(tmp_path, monkeypatch):
    cohorts, seed = _cohorts(), OTHER_SEED
    out_dir = tmp_path / "new" / "results"

    result, calls = _recorded_run(monkeypatch, cohorts, out_dir, seed)

    assert _load(out_dir / RESULT_NAME) == result
    assert set(result) == set(cohorts)
    for tenant, cohort in cohorts.items():
        entry = result[tenant]
        labels, train, test, test_patients = _split(cohort, seed)
        n_test, n_test_pos = len(test), int(sum(labels[i] for i in test))
        assert set(entry) == ENTRY_KEYS
        _check_counts(entry, len(train), n_test, n_test_pos)
        assert (entry["seed"], entry["test_share"]) == (seed, TEST_SHARE)
        assert (entry["data"], entry["note"]) == ("synthetic", "")
        assert 0.6 < entry["auroc"] <= 1.0, "the model learns what the labs, codes and stays show"
        assert 0.0 < entry["f1"] <= 1.0
        _check_own_functions(entry, calls, labels[test].tolist())

        # Labels of test patients never reach the model: inverted, they turn exactly the same ranking around.
        inverted = _relabelled(
            cohort,
            lambda row, held_out=test_patients: row["readmitted_30d"] != (row["patient_id"] in held_out),
        )
        turned = run_flat_readmission({tenant: inverted}, tmp_path, seed)[tenant]
        assert turned["auroc"] == pytest.approx(1 - entry["auroc"], abs=1e-9)
        _check_f1_pair(entry["f1"], turned["f1"], n_test, n_test_pos)

        # One class on the test side leaves F1; one class on the train side leaves no model at all.
        for empty_side in ("test", "train"):
            one_class = _relabelled(
                cohort,
                lambda row, held_out=test_patients, on_test=empty_side == "test": (
                    row["readmitted_30d"] and (row["patient_id"] in held_out) != on_test
                ),
            )
            entry = run_flat_readmission({tenant: one_class}, tmp_path / empty_side, seed)[tenant]
            assert _load(tmp_path / empty_side / RESULT_NAME) == {tenant: entry}
            assert set(entry) == ENTRY_KEYS
            _check_counts(entry, len(train), n_test, 0 if empty_side == "test" else n_test_pos)
            assert entry["auroc"] is None
            assert entry["f1"] == (0.0 if empty_side == "test" else None)
            assert entry["note"].strip()


def test_a_failing_benchmark_does_not_stop_the_rest(tmp_path, monkeypatch):
    calls, lines = [], []

    def fails():
        calls.append("ragas_vanilla")
        raise RuntimeError("the model server is down")

    def stops():
        calls.append("vision")
        sys.exit(0)

    benchmarks = {
        "readmission_flat": lambda: calls.append("readmission_flat"),
        "ragas_vanilla": fails,
        "vision": stops,
        "sql_accuracy": lambda: calls.append("sql_accuracy"),
    }
    outcome = run_benchmarks(benchmarks, log=lines.append)

    assert list(outcome.items()) == [
        ("readmission_flat", "ok"),
        ("ragas_vanilla", "failed"),
        ("vision", "failed"),
        ("sql_accuracy", "ok"),
    ]
    assert calls == list(benchmarks), "each benchmark runs once, in order"
    assert all(any(name in line for line in lines) for name in benchmarks)
    assert any("ragas_vanilla" in line and "RuntimeError" in line for line in lines), "the reason is logged"

    # main runs BENCHMARKS, then writes the tables, also when one failed.
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)

    def writes_accuracy():
        (tmp_path / "sql_accuracy.json").write_text('{"execution_accuracy": 0.85}', encoding="utf-8")

    tables = tmp_path / "report_tables.md"
    monkeypatch.setattr(runner, "BENCHMARKS", {"sql_accuracy": writes_accuracy})
    assert main([]) == 0
    assert _table(tables, "sql_accuracy.json") == [["metric", "value"], ["execution_accuracy", "0.85"]]

    tables.unlink()
    monkeypatch.setattr(runner, "BENCHMARKS", {"ragas_vanilla": fails, "sql_accuracy": writes_accuracy})
    assert main([]) == 1
    assert _section(tables, "ragas_vanilla.json") == ["not run"]
    assert _table(tables, "sql_accuracy.json") == [["metric", "value"], ["execution_accuracy", "0.85"]]


def test_report_tables_hold_only_the_numbers_of_usable_files(tmp_path):
    out = tmp_path / "tables" / "report_tables.md"
    results = tmp_path / "results"
    results.mkdir()
    per_clinic = {
        "Clinic_A": {"auroc": 0.8333333333333334, "n_test": 60, "data": "synthetic"},
        "Clinic_B": {"auroc": None, "n_test": 12, "data": "synthetic"},
    }
    (results / RESULT_NAME).write_text(json.dumps(per_clinic), encoding="utf-8")
    flat_result = {"execution_accuracy": 0.85, "questions": 20, "mean_rows": None}
    (results / "sql_accuracy.json").write_text(json.dumps(flat_result), encoding="utf-8")
    (results / "unknown.json").write_text('{"accuracy": 0.123}', encoding="utf-8")
    readmission_table = [
        ["clinic", "auroc", "n_test", "data"],
        ["Clinic_A", "0.8333333333333334", "60", "synthetic"],
        ["Clinic_B", "n/a", "12", "synthetic"],
    ]
    sql_table = [
        ["metric", "value"],
        ["execution_accuracy", "0.85"],
        ["questions", "20"],
        ["mean_rows", "n/a"],
    ]
    missing = [name for name in runner.RESULT_FILES if name not in (RESULT_NAME, "sql_accuracy.json")]

    assert write_report_tables(results, out) == missing

    assert {RESULT_NAME, "ragas_vanilla.json", "ragas_aegismed.json", "sql_accuracy.json"} <= set(
        runner.RESULT_FILES
    )
    headings = [line for line in out.read_text(encoding="utf-8").splitlines() if line.startswith("## ")]
    assert headings == [f"## {name}" for name in runner.RESULT_FILES], "known files only, each once"
    assert _table(out, RESULT_NAME) == readmission_table
    assert _table(out, "sql_accuracy.json") == sql_table
    for name in missing:
        assert _section(out, name) == ["not run"], name

    # A file that holds no usable result gives no number either, and the other tables stay.
    for content in UNUSABLE_FILES:
        (results / "ragas_vanilla.json").write_bytes(content)
        assert write_report_tables(results, out) == missing, content
        assert _section(out, "ragas_vanilla.json") == ["not run"], content
        assert _table(out, "sql_accuracy.json") == sql_table, content


def test_readmission_benchmark_runs_the_cohort_the_graph_model_uses(tmp_path, monkeypatch):
    calls = []

    def stand_in(tenant_id, n_patients, seed):
        calls.append((tenant_id, n_patients, seed))
        return _cohort(tenant_id)

    for module in (ehr, flat, runner):
        monkeypatch.setattr(module, "generate_cohort", stand_in, raising=False)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)

    runner.BENCHMARKS["readmission_flat"]()

    assert sorted(calls) == [("Clinic_A", 400, 42), ("Clinic_B", 400, 42)]
    # The file holds the scores of exactly those cohorts.
    expected = {tenant: _cohort(tenant) for tenant in ("Clinic_A", "Clinic_B")}
    assert _load(tmp_path / RESULT_NAME) == run_flat_readmission(expected, tmp_path / "direct", 42)
