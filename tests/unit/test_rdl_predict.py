from datetime import date

import pytest
import torch
from rdl_cohorts import joined, lab, make_cohort, patient, relabelled, rx, stay

from src.core.errors import AegisError, CrossTenantAccessError
from src.core.schemas import RDLPrognosis
from src.core.testing import make_ctx
from src.rdl import predict as rdl_predict
from src.rdl.model import ModelFileError, ReadmissionGNN, TrainedModel, load_model, model_path, save_model
from src.rdl.predict import Predictor

LATEST = stay("A-LATEST", date(2025, 3, 1), date(2025, 3, 10), diagnosis_code="I50.9")
OLDER = stay("A-OLDER", date(2024, 5, 1), date(2024, 5, 9), diagnosis_code="J18.9")


def _rows():
    return {
        "patients": [patient(1), patient(2), patient(3)],
        "admissions": [LATEST, OLDER, stay("A-TWO", date(2025, 6, 1), date(2025, 6, 3), patient_id="A-0002")],
        "lab_panels": [
            lab("A-L1", "A-LATEST", date(2025, 3, 2), "Creatinine", 1.4),
            lab("A-L2", "A-OLDER", date(2024, 5, 2), "HbA1c", 6.0),
        ],
        "prescriptions": [rx("A-RX1", "A-LATEST", date(2025, 3, 3))],
    }


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    for seed, tenant in enumerate(("Clinic_A", "Clinic_B")):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            save_model(TrainedModel(tenant, seed, ReadmissionGNN()), folder)
    return folder


@pytest.fixture
def predict(models_dir):
    predictor = Predictor(models_dir)
    return lambda rows, patient_id="A-0001", tenant="Clinic_A": predictor.predict(
        make_ctx(tenant), patient_id, rows
    )


def _scoring(monkeypatch, score):
    """Makes the clinic's model give every admission this score."""

    class Fixed:
        def scores(self, rows, admissions):
            return [score for _ in admissions]

    monkeypatch.setattr(rdl_predict, "load_model", lambda models_dir, tenant_id: Fixed())


def test_the_prognosis_is_the_models_score_of_the_latest_admission(predict, models_dir):
    prognosis = predict(_rows())
    (score,) = load_model(models_dir, "Clinic_A").scores(_rows(), [LATEST])
    assert isinstance(prognosis, RDLPrognosis)
    assert (prognosis.tenant_id, prognosis.patient_id) == ("Clinic_A", "A-0001")
    assert prognosis.readmission_risk == score
    assert prognosis.model.strip()


@pytest.mark.parametrize(
    ("score", "label"), [(0.0, "Low"), (0.4999, "Low"), (0.5, "High"), (0.5001, "High"), (1.0, "High")]
)
def test_a_risk_of_a_half_or_more_is_high(predict, monkeypatch, score, label):
    _scoring(monkeypatch, score)
    prognosis = predict(_rows())
    assert (prognosis.readmission_risk, prognosis.label) == (score, label)


@pytest.mark.parametrize("order", [[0, 1, 2], [1, 0, 2], [2, 1, 0]])
def test_the_latest_admission_goes_by_its_admit_date(predict, models_dir, order):
    rows = _rows()
    prognosis = predict({**rows, "admissions": [rows["admissions"][i] for i in order]})
    (score,) = load_model(models_dir, "Clinic_A").scores(_rows(), [LATEST])
    assert prognosis.readmission_risk == score


def _served(predict, models_dir, admissions):
    """The admission id whose score is served."""
    rows = {**_rows(), "admissions": admissions}
    risk = predict(rows).readmission_risk
    model = load_model(models_dir, "Clinic_A")
    (served,) = [a["admission_id"] for a in admissions if model.scores(rows, [a]) == [risk]]
    return served


def test_a_longer_stay_of_the_same_admit_date_is_the_latest(predict, models_dir):
    short = stay("A-Z", date(2025, 4, 1), date(2025, 4, 2), diagnosis_code="N18.4")
    long = stay("A-B", date(2025, 4, 1), date(2025, 4, 9), diagnosis_code="S72.0")
    still_in = stay("A-A", date(2025, 4, 1), None, diagnosis_code="C34.1")
    for admissions in ([short, long], [long, short]):
        assert _served(predict, models_dir, admissions) == "A-B"
    for admissions in ([short, long, still_in], [still_in, long, short]):
        assert _served(predict, models_dir, admissions) == "A-A"


def test_an_admission_with_no_admit_date_is_served_only_when_it_is_the_one(predict, models_dir):
    undated = stay("A-Z", None, date(2025, 9, 9), diagnosis_code="N18.4")
    assert _served(predict, models_dir, [undated, OLDER]) == "A-OLDER"
    assert _served(predict, models_dir, [undated]) == "A-Z"


def test_an_unknown_patient_has_no_prognosis(predict):
    for patient_id in ("A-9999", "", "a-0001", "A-0001 ", "A-PROT-01"):
        assert predict(_rows(), patient_id) is None
    assert predict({table: [] for table in _rows()}) is None


def test_a_patient_with_no_admission_has_no_prognosis(predict):
    assert predict(_rows(), "A-0003") is None


def test_a_patient_id_of_the_other_clinic_is_refused(predict):
    clinic_b = make_cohort("Clinic_B", 2)
    for rows, patient_id, tenant in (
        (_rows(), "B-0001", "Clinic_A"),
        (_rows(), "B-00012", "Clinic_A"),
        (clinic_b, "A-0001", "Clinic_B"),
    ):
        with pytest.raises(CrossTenantAccessError):
            predict(rows, patient_id, tenant)


@pytest.mark.parametrize("table", ["patients", "admissions", "lab_panels", "prescriptions"])
@pytest.mark.parametrize("tenant", ["Clinic_B", "SHARED", None])
def test_rows_of_another_clinic_are_refused(predict, table, tenant):
    rows = _rows()
    foreign = {**rows, table: [*rows[table], {**rows[table][0], "tenant_id": tenant}]}
    with pytest.raises(CrossTenantAccessError) as refused:
        predict(foreign)
    assert "\n" not in str(refused.value) and "Clinic" not in str(refused.value)


def test_the_clinics_own_model_scores_its_rows(predict, models_dir):
    clinic_b = make_cohort("Clinic_B", 2)
    risk = predict(clinic_b, "B-0001", "Clinic_B").readmission_risk
    latest = max(
        (a for a in clinic_b["admissions"] if a["patient_id"] == "B-0001"), key=lambda a: a["admit_date"]
    )
    own, other = (
        load_model(models_dir, tenant).scores(clinic_b, [latest])[0] for tenant in ("Clinic_B", "Clinic_A")
    )
    assert risk == own != other


CHANGES_NOTHING = {
    "labs and prescriptions after the discharge": {
        "lab_panels": [
            lab(f"A-X{i}", s, date(2025, 3, 11), "HbA1c", 50.0) for i, s in enumerate(("A-LATEST", None))
        ],
        "prescriptions": [rx("A-X9", "A-LATEST", date(2025, 4, 1), "Morphine")],
    },
    "an overlapping stay": {
        "admissions": [stay("A-X", date(2025, 2, 25), date(2025, 3, 15), diagnosis_code="N18.4")],
        "lab_panels": [lab("A-X1", "A-X", date(2025, 3, 5), "Hemoglobin", 1.0)],
    },
    "another patient": {
        "patients": [patient(4, birth_date=date(1930, 1, 1), sex="M")],
        "admissions": [stay("A-X", date(2025, 9, 1), date(2025, 9, 20), patient_id="A-0004")],
        "lab_panels": [lab("A-X1", "A-X", date(2025, 9, 2), "HbA1c", 50.0, patient_id="A-0004")],
    },
}


@pytest.mark.parametrize("extra", CHANGES_NOTHING.values(), ids=CHANGES_NOTHING.keys())
def test_rows_after_the_discharge_or_of_another_patient_leave_the_prediction(predict, extra):
    assert predict(joined(_rows(), extra)) == predict(_rows())


def test_a_later_stay_leaves_the_score_of_an_earlier_one(models_dir):
    later = {
        "admissions": [stay("A-X", date(2025, 3, 10), date(2025, 3, 20), diagnosis_code="N18.4")],
        "lab_panels": [lab("A-X1", "A-X", date(2025, 3, 10), "HbA1c", 50.0)],
    }
    model = load_model(models_dir, "Clinic_A")
    assert model.scores(joined(_rows(), later), [LATEST]) == model.scores(_rows(), [LATEST])


def test_no_label_changes_the_prediction(predict):
    for label in (True, False, None):
        assert predict(relabelled(_rows(), lambda r, value=label: value)) == predict(_rows())


CHANGES_THE_RISK = {
    "a lab of the stay": {"lab_panels": [lab("A-X", "A-LATEST", date(2025, 3, 10), "HbA1c", 9.0)]},
    "a lab of no stay": {"lab_panels": [lab("A-X", None, date(2025, 1, 1), "HbA1c", 9.0)]},
    "a prescription": {"prescriptions": [rx("A-X", "A-LATEST", date(2025, 3, 10), "Morphine")]},
    "an earlier stay": {"admissions": [stay("A-X", date(2023, 1, 1), date(2023, 1, 9))]},
}


@pytest.mark.parametrize("extra", CHANGES_THE_RISK.values(), ids=CHANGES_THE_RISK.keys())
def test_what_is_known_at_discharge_changes_the_risk(predict, extra):
    assert predict(joined(_rows(), extra)).readmission_risk != predict(_rows()).readmission_risk


def test_any_stored_value_has_a_prognosis(predict):
    rows = _rows()
    bare = stay("A-X", None, None, diagnosis_code=None, diagnosis=None, readmitted_30d=None)
    odd = {
        "patients": [patient(1, birth_date=None, sex=None, full_name=None)],
        "admissions": [bare],
        "lab_panels": [lab("A-X1", "A-GONE", None, None, float("nan"), unit=None)],
        "prescriptions": [rx("A-X2", None, None, None, dose=None, patient_id=None)],
    }
    assert 0 <= predict(odd).readmission_risk <= 1
    extremes = [lab(f"A-X{i}", "A-LATEST", date(2025, 3, 2), "WBC", v) for i, v in enumerate((1e308, -1e308))]
    assert 0 <= predict(joined(rows, {"lab_panels": extremes})).readmission_risk <= 1


def test_the_model_of_another_clinic_is_refused(models_dir, tmp_path):
    model_path(tmp_path, "Clinic_B").write_bytes(model_path(models_dir, "Clinic_A").read_bytes())
    clinic_b = make_cohort("Clinic_B", 2)
    with pytest.raises(ModelFileError) as refused:
        Predictor(tmp_path).predict(make_ctx("Clinic_B"), "B-0001", clinic_b)
    assert isinstance(refused.value, AegisError)


def test_with_no_model_at_all_there_is_no_predictor(tmp_path):
    for folder in (tmp_path, tmp_path / "missing"):
        with pytest.raises(FileNotFoundError):
            Predictor(folder)


def test_a_clinic_with_no_model_yet_leaves_the_other_ones(models_dir, tmp_path):
    model_path(tmp_path, "Clinic_A").write_bytes(model_path(models_dir, "Clinic_A").read_bytes())
    predictor = Predictor(tmp_path)
    assert predictor.predict(make_ctx("Clinic_A"), "A-0001", _rows()) is not None
    with pytest.raises(FileNotFoundError):
        predictor.predict(make_ctx("Clinic_B"), "B-0001", make_cohort("Clinic_B", 2))


def test_a_newly_trained_model_is_used_at_once(models_dir, tmp_path):
    model_path(tmp_path, "Clinic_A").write_bytes(model_path(models_dir, "Clinic_A").read_bytes())
    predictor = Predictor(tmp_path)
    before = predictor.predict(make_ctx(), "A-0001", _rows())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        save_model(TrainedModel("Clinic_A", 9, ReadmissionGNN()), tmp_path)
    assert predictor.predict(make_ctx(), "A-0001", _rows()) != before
