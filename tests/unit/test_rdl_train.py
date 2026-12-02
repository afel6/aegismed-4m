import json
import os
import subprocess
import sys
import types
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch
from rdl_cohorts import make_cohort, patient, quarter_split, relabelled, stay

from src.core.constants import SCHEMA_COLUMNS
from src.rdl import train as rdl_train
from src.rdl.train import RESULT_NAME, auroc, f1, run_rdl, train_tenant

REPO_ROOT = Path(__file__).resolve().parents[2]
NEW_PROCESS_TIMEOUT_S = 300
NEW_PROCESS_SCRIPT = (
    "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
    "from test_rdl_train import SEED, _cohorts, quarter_split, run_rdl; "
    "run_rdl(_cohorts(), Path(sys.argv[2]), SEED, quarter_split)"
)
SEED = 42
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


def _cohorts():
    """Both clinics' tables; what the sicker stay means for readmission is the other way round in Clinic_B."""
    return {"Clinic_A": make_cohort(), "Clinic_B": make_cohort("Clinic_B", reverse=True)}


def _sides(cohort, seed=SEED):
    labels = [int(r["readmitted_30d"]) for r in cohort["admissions"]]
    train, test = quarter_split([r["patient_id"] for r in cohort["admissions"]], seed)
    return labels, train, test


def _held_out(cohort, seed=SEED):
    """The patients on the test side."""
    _, _, test = _sides(cohort, seed)
    return {cohort["admissions"][i]["patient_id"] for i in test}


def _no_constant(text):
    raise AssertionError(f"{text} is no JSON number")


def _load(out_dir):
    return json.loads((out_dir / RESULT_NAME).read_text(encoding="utf-8"), parse_constant=_no_constant)


@pytest.fixture
def brief(monkeypatch):
    """Training of a few epochs, where a test does not ask what the model learns."""
    monkeypatch.setattr(rdl_train, "EPOCHS", 3)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("run") / "new" / "results"
    return run_rdl(_cohorts(), out_dir, SEED, quarter_split), out_dir


def test_the_file_holds_what_is_returned_with_the_keys_of_the_flat_baseline(run):
    result, out_dir = run
    assert RESULT_NAME == "rdl_graph.json"
    assert _load(out_dir) == result
    assert list(result) == ["Clinic_A", "Clinic_B"]
    for tenant, cohort in _cohorts().items():
        entry = result[tenant]
        labels, train, test = _sides(cohort)
        n_test, n_test_pos = len(test), sum(labels[i] for i in test)
        assert set(entry) == ENTRY_KEYS
        assert (entry["n_train"], entry["n_test"], entry["n_test_pos"]) == (len(train), n_test, n_test_pos)
        assert entry["positive_rate"] == pytest.approx(n_test_pos / n_test)
        assert entry["f1_all_positive"] == pytest.approx(2 * n_test_pos / (n_test + n_test_pos))
        assert (entry["seed"], entry["test_share"]) == (SEED, 0.25)
        assert (entry["data"], entry["note"]) == ("synthetic", "")


def test_the_model_learns_what_the_train_rows_show(run):
    result, _ = run
    for tenant, entry in result.items():
        assert 0.7 < entry["auroc"] <= 1.0, tenant
        assert 0.0 < entry["f1"] <= 1.0, tenant


def test_the_same_seed_gives_the_same_file_also_in_a_new_process(run, tmp_path):
    _, out_dir = run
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
        assert (tmp_path / hash_seed / RESULT_NAME).read_bytes() == (out_dir / RESULT_NAME).read_bytes()


def test_the_seed_matters(brief, tmp_path):
    cohort = make_cohort()
    models = [train_tenant(cohort, seed) for seed in (SEED, SEED + 1)]
    scores = [model.scores(cohort, cohort["admissions"]) for model in models]
    assert scores[0] != scores[1]
    assert run_rdl({"Clinic_A": cohort}, tmp_path, 7, quarter_split)["Clinic_A"]["seed"] == 7


def test_clinics_never_mix(run, tmp_path):
    result, _ = run
    cohorts = _cohorts()
    other_b = make_cohort("Clinic_B", 8)
    one_class_b = relabelled(other_b, lambda r: False)
    for together in (
        {"Clinic_A": cohorts["Clinic_A"]},
        {"Clinic_B": other_b, "Clinic_A": cohorts["Clinic_A"]},
        {"Clinic_B": one_class_b, "Clinic_A": cohorts["Clinic_A"]},
    ):
        assert run_rdl(together, tmp_path, SEED, quarter_split)["Clinic_A"] == result["Clinic_A"]


def test_no_label_or_row_of_a_test_patient_reaches_the_model(run, tmp_path):
    result, _ = run
    cohort = make_cohort()
    held_out = _held_out(cohort)
    inverted = relabelled(cohort, lambda r: r["readmitted_30d"] != (r["patient_id"] in held_out))

    turned = run_rdl({"Clinic_A": inverted}, tmp_path, SEED, quarter_split)["Clinic_A"]

    assert turned["auroc"] == pytest.approx(1 - result["Clinic_A"]["auroc"], abs=1e-9)
    doubled = {
        **relabelled(cohort, lambda r: r["readmitted_30d"] or r["patient_id"] in held_out),
        "lab_panels": [
            {**r, "value": r["value"] * 2 if r["patient_id"] in held_out else r["value"]}
            for r in cohort["lab_panels"]
        ],
    }
    train_rows = {t: [r for r in rows if r["patient_id"] not in held_out] for t, rows in cohort.items()}
    _, train, _ = _sides(cohort)
    expected = train_tenant(train_rows, SEED).scores(train_rows, train_rows["admissions"])
    assert _scores_of_run(doubled, train, tmp_path) == expected


def _scores_of_run(cohort, admissions, out_dir):
    """The scores, for the given rows, of the model run_rdl trains."""
    models = []
    original = rdl_train._fit

    def kept(*args):
        models.append(original(*args))
        return models[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rdl_train, "_fit", kept)
        run_rdl({"Clinic_A": cohort}, out_dir, SEED, quarter_split)
    (model,) = models
    return model.scores(cohort, [cohort["admissions"][i] for i in admissions])


def test_one_class_on_a_side_gives_null_with_a_note(brief, tmp_path):
    cohort = make_cohort()
    labels, train, test = _sides(cohort)
    held_out = _held_out(cohort)

    def entry(label):
        result = run_rdl({"Clinic_A": relabelled(cohort, label)}, tmp_path, SEED, quarter_split)
        assert _load(tmp_path) == result
        assert set(result["Clinic_A"]) == ENTRY_KEYS
        assert result["Clinic_A"]["note"].strip()
        return result["Clinic_A"]

    no_test_positive = entry(lambda r: r["readmitted_30d"] and r["patient_id"] not in held_out)
    assert (no_test_positive["auroc"], no_test_positive["f1"]) == (None, 0.0)
    assert (no_test_positive["n_test_pos"], no_test_positive["positive_rate"]) == (0, 0.0)
    assert no_test_positive["f1_all_positive"] == 0.0

    all_test_positive = entry(lambda r: r["readmitted_30d"] or r["patient_id"] in held_out)
    assert all_test_positive["auroc"] is None
    assert 0.0 <= all_test_positive["f1"] <= 1.0
    assert all_test_positive["f1_all_positive"] == 1.0

    for one_class in (False, True):
        no_model = entry(lambda r, c=one_class: r["readmitted_30d"] if r["patient_id"] in held_out else c)
        assert (no_model["auroc"], no_model["f1"]) == (None, None)
        assert (no_model["n_train"], no_model["n_test"]) == (len(train), len(test))
        assert no_model["n_test_pos"] == sum(labels[i] for i in test)


def test_cohorts_that_are_not_one_clinics_are_refused(tmp_path):
    cohort_a, cohort_b = make_cohort(n_patients=8), make_cohort("Clinic_B", n_patients=8)
    mixed = {**cohort_a, "lab_panels": [*cohort_a["lab_panels"], cohort_b["lab_panels"][0]]}
    unlabelled = relabelled(cohort_a, lambda r: None)
    empty = {table: [] for table in SCHEMA_COLUMNS}
    for cohort in (cohort_b, mixed, unlabelled, empty):
        with pytest.raises(ValueError):
            run_rdl({"Clinic_A": cohort}, tmp_path, SEED, quarter_split)
    assert not (tmp_path / RESULT_NAME).exists()


def test_a_split_with_a_patient_on_both_sides_is_refused(tmp_path):
    def rows_of_one_patient_apart(patient_ids, seed):
        return np.arange(0, len(patient_ids), 2), np.arange(1, len(patient_ids), 2)

    with pytest.raises(ValueError):
        run_rdl({"Clinic_A": make_cohort()}, tmp_path, SEED, rows_of_one_patient_apart)


@pytest.mark.parametrize(
    "sides",
    [
        lambda n: (range(n), []),
        lambda n: ([], range(n)),
        lambda n: (range(n - 1), [n - 2]),
        lambda n: (range(n // 2), range(n // 2 + 1, n)),
        lambda n: (range(n // 2), range(n // 2, n + 1)),
    ],
)
def test_a_split_that_is_no_split_of_the_rows_is_refused(tmp_path, sides):
    cohort = make_cohort(n_patients=8)
    with pytest.raises(ValueError):
        run_rdl({"Clinic_A": cohort}, tmp_path, SEED, lambda ids, seed: sides(len(ids)))


def test_the_split_gets_the_patient_of_every_admission_in_order(brief, tmp_path):
    cohort, calls = make_cohort(), []

    def recorded(patient_ids, seed):
        calls.append((patient_ids, seed))
        return quarter_split(patient_ids, seed)

    run_rdl({"Clinic_A": cohort}, tmp_path, 7, recorded)
    assert calls == [([r["patient_id"] for r in cohort["admissions"]], 7)]


def test_the_default_split_is_the_baselines_looked_up_at_call_time(brief, tmp_path, monkeypatch):
    calls = []

    def split_by_patient(patient_ids, seed, test_share=0.25):
        calls.append(test_share)
        return quarter_split(patient_ids, seed)

    baseline = types.ModuleType("eval.baselines.flat_readmission")
    baseline.split_by_patient = split_by_patient
    monkeypatch.setitem(sys.modules, "eval.baselines.flat_readmission", baseline)

    cohorts = {"Clinic_A": make_cohort()}
    by_default = run_rdl(cohorts, tmp_path, SEED)
    assert calls == [0.25]
    assert by_default == run_rdl(cohorts, tmp_path, SEED, quarter_split)


def test_train_tenant_gives_the_clinics_own_model():
    cohort = make_cohort("Clinic_B", 12)
    model = train_tenant(cohort, SEED)
    again = train_tenant(cohort, SEED)
    assert (model.tenant_id, model.seed) == ("Clinic_B", SEED)
    scores = model.scores(cohort, cohort["admissions"])
    assert scores == again.scores(cohort, cohort["admissions"])
    readmitted = [s for s, r in zip(scores, cohort["admissions"], strict=True) if r["readmitted_30d"]]
    others = [s for s, r in zip(scores, cohort["admissions"], strict=True) if not r["readmitted_30d"]]
    assert np.mean(readmitted) > np.mean(others) + 0.2


def test_a_row_with_no_label_is_not_trained_on(brief):
    cohort = make_cohort(n_patients=12)
    unlabelled = cohort["admissions"][-1]["admission_id"]
    labels = {r["admission_id"]: r["readmitted_30d"] for r in cohort["admissions"]}
    without = {**cohort, "admissions": cohort["admissions"][:-1]}
    with_null = relabelled(
        cohort, lambda r: None if r["admission_id"] == unlabelled else labels[r["admission_id"]]
    )
    models = [train_tenant(rows, SEED) for rows in (with_null, without)]
    scores = [model.scores(cohort, cohort["admissions"]) for model in models]
    assert scores[0] == scores[1]


@pytest.mark.parametrize("label", [True, False, None])
def test_labels_of_one_class_train_no_model(label):
    with pytest.raises(ValueError):
        train_tenant(relabelled(make_cohort(n_patients=4), lambda r: label), SEED)


def test_rows_of_two_clinics_train_no_model():
    mixed = {t: [*rows, *make_cohort("Clinic_B", 2)[t]] for t, rows in make_cohort(n_patients=4).items()}
    with pytest.raises(ValueError):
        train_tenant(mixed, SEED)


def test_the_rare_class_weighs_as_much_as_the_common_one():
    """Rows that all look the same, one in eight readmitted: weighted, their score is 0.5 and not 0.125."""
    numbers = range(1, 33)
    cohort = {
        "patients": [patient(n) for n in numbers],
        "admissions": [
            stay(
                f"A-{n}",
                date(2025, 3, 1),
                date(2025, 3, 10),
                patient_id=f"A-{n:04d}",
                readmitted_30d=n % 8 == 0,
            )
            for n in numbers
        ],
        "lab_panels": [],
        "prescriptions": [],
    }
    scores = train_tenant(cohort, SEED).scores(cohort, cohort["admissions"])
    assert scores == pytest.approx([0.5] * len(scores), abs=0.1)


def test_training_leaves_the_random_state_and_the_threads_as_they_were(brief):
    threads, state = torch.get_num_threads(), torch.random.get_rng_state()
    train_tenant(make_cohort(n_patients=4), SEED)
    assert torch.get_num_threads() == threads
    assert torch.equal(torch.random.get_rng_state(), state)

    torch.manual_seed(1)
    first = train_tenant(make_cohort(n_patients=4), SEED)
    torch.manual_seed(2)
    second = train_tenant(make_cohort(n_patients=4), SEED)
    cohort = make_cohort(n_patients=4)
    assert first.scores(cohort, cohort["admissions"]) == second.scores(cohort, cohort["admissions"])


def test_auroc_counts_ties_half():
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.4, 0.8]) == pytest.approx(0.875)
    assert auroc([1, 0, 1, 0, 1], [0.9, 0.9, 0.3, 0.3, 0.3]) == pytest.approx(2.5 / 6)
    assert auroc([0, 1, 0, 1, 1], [0.5] * 5) == pytest.approx(0.5)
    assert auroc([1, 1, 0], [0.1, 0.2, 0.3]) == pytest.approx(0.0)


def test_f1_calls_a_score_at_the_threshold_positive():
    assert f1([1, 1, 0, 0, 1], [0.9, 0.2, 0.8, 0.1, 0.5]) == pytest.approx(4 / 6)
    assert f1([1, 0], [0.1, 0.2]) == 0.0
    assert f1([0, 0], [0.1, 0.2]) == 0.0
