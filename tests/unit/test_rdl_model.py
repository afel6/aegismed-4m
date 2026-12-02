from datetime import date

import pytest
import torch
from rdl_cohorts import lab, make_cohort, patient, rx, stay

from src.core.errors import AegisError
from src.rdl.model import ModelFileError, ReadmissionGNN, TrainedModel, load_model, model_path, save_model

SEED = 42


def _untrained(tenant="Clinic_A", seed=SEED):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return TrainedModel(tenant, seed, ReadmissionGNN())


@pytest.fixture(scope="module")
def cohort():
    return make_cohort(n_patients=6)


def test_scores_are_one_probability_per_admission(cohort):
    scores = _untrained().scores(cohort, cohort["admissions"])
    assert len(scores) == len(cohort["admissions"])
    assert all(isinstance(score, float) and 0 <= score <= 1 for score in scores)
    assert _untrained().scores(cohort, []) == []


def test_every_node_type_reaches_the_score(cohort):
    admission = cohort["admissions"][1]
    model = _untrained()
    score = model.scores(cohort, [admission])
    for table in ("patients", "lab_panels", "prescriptions"):
        assert model.scores({**cohort, table: []}, [admission]) != score, table
    assert model.scores({**cohort, "admissions": [admission]}, [admission]) != score, "the earlier stay"


def test_the_number_of_prescriptions_counts():
    target = stay("A-THIS", date(2025, 3, 1), date(2025, 3, 10))
    drugs = [rx(f"A-{i}", "A-THIS", date(2025, 3, 2)) for i in range(2)]
    rows = {"patients": [patient(1)], "admissions": [target], "lab_panels": []}
    model = _untrained()
    (one,), (two,) = (model.scores({**rows, "prescriptions": drugs[:n]}, [target]) for n in (1, 2))
    assert one != pytest.approx(two, abs=1e-4)


def test_a_patient_with_very_many_labs_still_has_a_score():
    target = stay("A-THIS", date(2025, 3, 1), date(2025, 3, 10))
    labs = [lab(f"A-{i}", "A-THIS", date(2025, 3, 2), "HbA1c", 1e308) for i in range(5000)]
    rows = {"patients": [patient(1)], "admissions": [target], "lab_panels": labs, "prescriptions": []}
    (score,) = _untrained().scores(rows, [target])
    assert 0 <= score <= 1


def test_an_admission_scores_the_same_alone_and_among_others(cohort):
    model = _untrained()
    together = model.scores(cohort, cohort["admissions"])
    alone = [model.scores(cohort, [admission])[0] for admission in cohort["admissions"]]
    assert together == pytest.approx(alone, abs=1e-6)


def test_a_saved_model_scores_the_same_after_loading(cohort, tmp_path):
    model = _untrained()
    path = save_model(model, tmp_path / "new" / "models")

    loaded = load_model(tmp_path / "new" / "models", "Clinic_A")

    assert path == model_path(tmp_path / "new" / "models", "Clinic_A")
    assert path.suffix == ".pt", "git ignores *.pt"
    assert (loaded.tenant_id, loaded.seed) == ("Clinic_A", SEED)
    assert loaded.scores(cohort, cohort["admissions"]) == model.scores(cohort, cohort["admissions"])
    assert [file.name for file in path.parent.iterdir()] == [path.name], "no temporary file is left"


def test_saving_again_replaces_the_file(cohort, tmp_path):
    save_model(_untrained(seed=1), tmp_path)
    save_model(_untrained(seed=2), tmp_path)
    loaded = load_model(tmp_path, "Clinic_A")
    second = _untrained(seed=2)
    assert loaded.seed == 2
    assert loaded.scores(cohort, cohort["admissions"]) == second.scores(cohort, cohort["admissions"])


def test_each_clinic_has_its_own_file(tmp_path):
    save_model(_untrained("Clinic_A", 1), tmp_path)
    save_model(_untrained("Clinic_B", 2), tmp_path)
    assert (load_model(tmp_path, "Clinic_A").seed, load_model(tmp_path, "Clinic_B").seed) == (1, 2)


def test_the_file_of_another_clinic_is_refused(tmp_path):
    save_model(_untrained("Clinic_A"), tmp_path)
    model_path(tmp_path, "Clinic_A").rename(model_path(tmp_path, "Clinic_B"))
    with pytest.raises(ModelFileError):
        load_model(tmp_path, "Clinic_B")


def test_a_missing_file_is_named_as_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path, "Clinic_A")


class _Code:
    """Not a tensor: loading it would run code."""

    def __reduce__(self):
        return (print, ("loaded code",))


def _payload(**changes):
    payload = {"tenant_id": "Clinic_A", "seed": SEED, "state": ReadmissionGNN().state_dict()}
    return {**payload, **changes}


BROKEN = {
    "code": _Code(),
    "a list": [1, 2],
    "no tenant": {key: value for key, value in _payload().items() if key != "tenant_id"},
    "no state": {key: value for key, value in _payload().items() if key != "state"},
    "another network": _payload(state={"weight": torch.zeros(2)}),
    "a seed that is no number": _payload(seed="42"),
    "a tenant that is no tenant": _payload(tenant_id=None),
}


@pytest.mark.parametrize("content", BROKEN.values(), ids=BROKEN.keys())
def test_a_file_with_other_content_is_refused(content, tmp_path, capsys):
    torch.save(content, model_path(tmp_path, "Clinic_A"))
    _refused_with_one_friendly_line(tmp_path)
    assert capsys.readouterr().out == "", "no code of the file ran"


@pytest.mark.parametrize("content", [b"", b"not a model", b"PK\x03\x04 cut off"])
def test_a_damaged_file_is_refused(content, tmp_path):
    model_path(tmp_path, "Clinic_A").write_bytes(content)
    _refused_with_one_friendly_line(tmp_path)


def test_a_folder_in_place_of_the_file_is_refused(tmp_path):
    model_path(tmp_path, "Clinic_A").mkdir()
    _refused_with_one_friendly_line(tmp_path)


def test_weights_that_are_no_numbers_give_no_score(cohort, tmp_path):
    weights = ReadmissionGNN().state_dict()
    state = {name: torch.full_like(value, float("nan")) for name, value in weights.items()}
    torch.save(_payload(state=state), model_path(tmp_path, "Clinic_A"))
    with pytest.raises(ModelFileError):
        load_model(tmp_path, "Clinic_A").scores(cohort, cohort["admissions"])


def _refused_with_one_friendly_line(models_dir):
    with pytest.raises(ModelFileError) as refused:
        load_model(models_dir, "Clinic_A")
    line = str(refused.value)
    assert isinstance(refused.value, AegisError)
    assert line.strip() and "\n" not in line and str(models_dir) not in line
