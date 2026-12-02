import random
from datetime import date, timedelta

import pytest
import torch
from rdl_cohorts import joined, lab, make_cohort, patient, relabelled, rx, stay

from src.core.constants import BIOMARKER_UNITS, SCHEMA_COLUMNS
from src.rdl.graph import EDGE_TYPES, NODE_DIMS, build_graph, tenant_of

DISCHARGE = date(2025, 3, 10)
THIS_STAY = stay("A-THIS", date(2025, 3, 1), DISCHARGE, diagnosis_code="I50.9", readmitted_30d=True)
EARLIER_STAY = stay("A-EARLIER", date(2025, 1, 1), date(2025, 1, 5))


def _history():
    """One patient with the stay to score, an earlier stay and rows known at discharge."""
    return {
        "patients": [patient(1)],
        "admissions": [THIS_STAY, EARLIER_STAY],
        "lab_panels": [
            lab("A-L1", "A-THIS", date(2025, 3, 2), "Creatinine", 1.4),
            lab("A-L2", "A-EARLIER", date(2025, 1, 2), "Glucose", 110.0),
            lab("A-L3", None, date(2025, 2, 1), "WBC", 8.5),
        ],
        "prescriptions": [rx("A-RX1", "A-THIS", date(2025, 3, 3))],
    }


def _tensors(graph):
    """Everything of a graph the model reads, by name."""
    nodes = {name: graph[name].x for name in NODE_DIMS}
    edges = {edge: graph[edge].edge_index for edge in EDGE_TYPES}
    return {**nodes, **edges, "target": graph["admission"].target}


def _same(graph, other):
    mine, theirs = _tensors(graph), _tensors(other)
    return all(torch.equal(mine[name], theirs[name]) for name in mine)


def _graph(rows):
    return build_graph(rows, [THIS_STAY])


def test_every_admission_is_a_target_once_and_in_order():
    cohort = make_cohort(n_patients=10)
    graph = build_graph(cohort, cohort["admissions"])

    target = graph["admission"].target
    assert target.tolist() == sorted(set(target.tolist()))
    assert len(target) == len(cohort["admissions"])
    assert {name: graph[name].x.shape[1] for name in NODE_DIMS} == NODE_DIMS
    backwards = build_graph(cohort, cohort["admissions"][::-1])
    features = graph["admission"].x[target]
    assert torch.equal(backwards["admission"].x[backwards["admission"].target], features.flip(0))


def test_subgraphs_of_two_admissions_share_no_node_and_no_edge():
    cohort = make_cohort(n_patients=4)
    graph = build_graph(cohort, cohort["admissions"])

    alone = [build_graph(cohort, [admission]) for admission in cohort["admissions"]]

    owner = {}
    for name in NODE_DIMS:
        assert torch.equal(graph[name].x, torch.cat([part[name].x for part in alone])), name
        owner[name] = torch.cat([torch.full((len(part[name].x),), i) for i, part in enumerate(alone)])
    for edge in EDGE_TYPES:
        source, target = graph[edge].edge_index
        assert len(source) > 0, edge
        assert torch.equal(owner[edge[0]][source], owner[edge[2]][target]), edge


def test_no_label_is_a_feature():
    cohort = make_cohort(n_patients=12)
    graph = build_graph(cohort, cohort["admissions"])
    for label in (lambda r: not r["readmitted_30d"], lambda r: False, lambda r: True, lambda r: None):
        other = relabelled(cohort, label)
        assert _same(build_graph(other, other["admissions"]), graph)


def test_nothing_that_names_a_patient_is_a_feature():
    cohort = make_cohort(n_patients=12)

    def renamed(r):
        personal = {"full_name": "Someone else", "national_id": "99999999990", "phone": "none"}
        new_id = f"A-{9999 - int(r['patient_id'][2:])}"
        return {**r, "patient_id": new_id, **(personal if "full_name" in r else {})}

    other = {table: [renamed(r) for r in rows] for table, rows in cohort.items()}
    assert _same(build_graph(other, other["admissions"]), build_graph(cohort, cohort["admissions"]))


def test_the_order_of_the_rows_changes_nothing():
    cohort = joined(
        _history(),
        {
            "lab_panels": [
                lab("A-L9", "A-THIS", date(2025, 3, 2), "Creatinine", 2.4),
                lab("A-L8", "A-THIS", date(2025, 3, 2), "Creatinine", 0.4),
            ],
            "admissions": [stay("A-EARLIEST", date(2024, 1, 1), date(2024, 1, 5), diagnosis_code="N18.4")],
        },
    )
    shuffled = {table: random.Random(3).sample(rows, len(rows)) for table, rows in cohort.items()}
    reversed_rows = {table: rows[::-1] for table, rows in cohort.items()}
    assert _same(_graph(shuffled), _graph(cohort))
    assert _same(_graph(reversed_rows), _graph(cohort))


LATER_ROWS = {
    "a readmission on the day of discharge": {
        "admissions": [stay("A-X", DISCHARGE, date(2025, 3, 20), diagnosis_code="N18.4")],
        "lab_panels": [lab("A-X1", "A-X", DISCHARGE, "HbA1c", 9.9)],
        "prescriptions": [rx("A-X2", "A-X", DISCHARGE, "Furosemide")],
    },
    "a one-day stay on the day of discharge": {
        "admissions": [stay("A-X", DISCHARGE, DISCHARGE, diagnosis_code="N18.4")],
        "lab_panels": [lab("A-X1", "A-X", DISCHARGE, "HbA1c", 9.9)],
    },
    "a stay admitted the same day": {
        "admissions": [stay("A-X", THIS_STAY["admit_date"], date(2025, 3, 2), diagnosis_code="N18.4")],
        "lab_panels": [lab("A-X1", "A-X", date(2025, 3, 2), "HbA1c", 9.9)],
    },
    "a later stay": {
        "admissions": [stay("A-X", date(2025, 6, 1), date(2025, 6, 5), readmitted_30d=True)],
        "lab_panels": [lab("A-X1", "A-X", date(2025, 3, 2), "HbA1c", 9.9)],
    },
    "an overlapping stay": {
        "admissions": [stay("A-X", date(2025, 2, 25), date(2025, 3, 15))],
        "lab_panels": [lab("A-X1", "A-X", date(2025, 3, 5), "Hemoglobin", 7.0)],
        "prescriptions": [rx("A-X2", "A-X", date(2025, 3, 5), "Morphine")],
    },
    "a stay with no dates": {
        "admissions": [stay("A-X", None, None), stay("A-Y", date(2025, 1, 2), None)],
        "lab_panels": [
            lab("A-X1", "A-X", date(2025, 1, 2), "HbA1c", 9.9),
            lab("A-Y1", "A-Y", date(2025, 1, 2), "HbA1c", 9.9),
        ],
    },
    "labs and prescriptions after the discharge": {
        "lab_panels": [
            lab(f"A-X{stay_id}{name}", stay_id, DISCHARGE + timedelta(days=1), name, 50.0)
            for stay_id in ("A-THIS", None)
            for name in BIOMARKER_UNITS
        ],
        "prescriptions": [rx("A-X2", s, DISCHARGE + timedelta(days=1), "Morphine") for s in ("A-THIS", None)],
    },
    "labs and prescriptions with no date": {
        "lab_panels": [lab("A-X1", "A-THIS", None, "Hemoglobin", 7.0)],
        "prescriptions": [rx("A-X2", "A-THIS", None, "Morphine")],
    },
    "a lab of a stay that does not exist": {
        "lab_panels": [lab("A-X1", "A-GONE", date(2025, 3, 2), "Hemoglobin", 7.0)],
    },
    "another patient": {
        "patients": [patient(2, birth_date=date(1930, 1, 1), sex="M")],
        "admissions": [stay("A-X", date(2024, 1, 1), date(2024, 2, 20), patient_id="A-0002")],
        "lab_panels": [
            lab("A-X1", "A-X", date(2024, 1, 2), "HbA1c", 13.0, patient_id="A-0002"),
            lab("A-X2", "A-THIS", date(2025, 3, 2), "Hemoglobin", 6.0, patient_id="A-0002"),
        ],
    },
    "rows of no patient": {
        "admissions": [stay("A-X", date(2024, 1, 1), date(2024, 2, 20), patient_id=None)],
        "lab_panels": [lab("A-X1", None, date(2024, 1, 2), "HbA1c", 13.0, patient_id=None)],
        "prescriptions": [rx("A-X2", None, date(2024, 1, 2), patient_id=None)],
    },
}


@pytest.mark.parametrize("later", LATER_ROWS.values(), ids=LATER_ROWS.keys())
def test_only_what_is_known_at_discharge_reaches_a_row(later):
    assert _same(_graph(joined(_history(), later)), _graph(_history()))


KNOWN_ROWS = {
    "a lab on the day of discharge": {"lab_panels": [lab("A-X", "A-THIS", DISCHARGE, "HbA1c", 9.0)]},
    "a lab of the earlier stay": {"lab_panels": [lab("A-X", "A-EARLIER", date(2025, 1, 5), "HbA1c", 9.0)]},
    "a lab of no stay": {"lab_panels": [lab("A-X", None, date(2025, 2, 2), "HbA1c", 9.0)]},
    "a prescription": {"prescriptions": [rx("A-X", "A-THIS", DISCHARGE, "Morphine")]},
    "an earlier stay": {"admissions": [stay("A-X", date(2024, 1, 1), date(2024, 1, 9))]},
    "a stay that ends with this one": {"admissions": [stay("A-X", date(2025, 2, 1), DISCHARGE)]},
}


@pytest.mark.parametrize("known", KNOWN_ROWS.values(), ids=KNOWN_ROWS.keys())
def test_what_is_known_at_discharge_does_reach_a_row(known):
    assert not _same(_graph(joined(_history(), known)), _graph(_history()))


@pytest.mark.parametrize(
    "change",
    [
        {"birth_date": date(1990, 1, 1)},
        {"sex": "M"},
        {"birth_date": None},
        {"sex": None},
    ],
)
def test_the_patient_is_a_feature(change):
    other = {**_history(), "patients": [patient(1, **change)]}
    assert not _same(_graph(other), _graph(_history()))


def test_age_is_taken_at_the_discharge():
    rows = _history()
    older = {**THIS_STAY, "admit_date": date(2035, 3, 1), "discharge_date": date(2035, 3, 10)}
    ages = [build_graph(rows, [admission])["patient"].x[0, 0].item() for admission in (THIS_STAY, older)]
    assert ages[1] - ages[0] == pytest.approx(0.1, abs=0.001), "a hundredth per year"


def test_the_latest_usable_value_of_a_biomarker_is_marked():
    def marked(*labs):
        rows = {**_history(), "lab_panels": list(labs)}
        x = _graph(rows)["lab"].x
        names = list(BIOMARKER_UNITS)
        return x[:, : len(names)], x[:, len(names) : 2 * len(names)]

    old = lab("A-1", "A-THIS", date(2025, 3, 2), "HbA1c", 9.0)
    new = lab("A-2", "A-THIS", date(2025, 3, 4), "HbA1c", 6.0)
    unusable = lab("A-3", "A-THIS", date(2025, 3, 5), "HbA1c", float("nan"))

    value, latest = marked(new, unusable, old)

    column = list(BIOMARKER_UNITS).index("HbA1c")
    assert value[:, column].tolist() == pytest.approx([(9 - 4.8) / 0.8, (6 - 4.8) / 0.8, 0.0])
    assert latest[:, column].tolist() == pytest.approx([0.0, (6 - 4.8) / 0.8, 0.0])


UNUSUAL = [None, float("nan"), float("inf"), float("-inf"), 1e308, -1e308, 0.0]


@pytest.mark.parametrize("value", UNUSUAL)
@pytest.mark.parametrize("test_name", ["HbA1c", "Unknown test", "", None])
def test_any_stored_lab_gives_finite_features(value, test_name):
    rows = joined(_history(), {"lab_panels": [lab("A-X", "A-THIS", DISCHARGE, test_name, value)]})
    graph = _graph(rows)
    assert all(torch.isfinite(graph[name].x).all() for name in NODE_DIMS)
    assert len(graph["lab"].x) == 4, "a lab with no usable value is still a row"


def test_every_nullable_column_may_be_null():
    admission = stay("A-THIS", None, None, diagnosis_code=None, diagnosis=None, readmitted_30d=None)
    rows = {
        "patients": [patient(1, birth_date=None, sex=None, full_name=None, national_id=None, phone=None)],
        "admissions": [admission],
        "lab_panels": [lab("A-X", None, None, None, None, unit=None)],
        "prescriptions": [rx("A-Y", None, None, None, dose=None)],
    }
    graph = build_graph(rows, [admission])
    assert all(torch.isfinite(graph[name].x).all() for name in NODE_DIMS)
    assert (len(graph["lab"].x), len(graph["prescription"].x), len(graph["admission"].x)) == (0, 0, 1)

    unknown_drug = rx("A-Y", "A-THIS", date(2025, 3, 2), None)
    known = _graph({**_history(), "prescriptions": [unknown_drug]})
    assert torch.isfinite(known["prescription"].x).all() and len(known["prescription"].x) == 1


@pytest.mark.parametrize(
    "dates",
    [
        (date(2025, 3, 10), date(2025, 3, 1)),
        (date.min, date.max),
        (date(2025, 3, 1), None),
        (None, date(2025, 3, 1)),
    ],
)
def test_any_stored_dates_give_finite_features(dates):
    admission = stay("A-THIS", *dates)
    rows = {**_history(), "patients": [patient(1, birth_date=date(2030, 1, 1))], "admissions": [admission]}
    graph = build_graph(rows, [admission])
    for name in ("patient", "admission"):
        assert torch.isfinite(graph[name].x).all() and graph[name].x.abs().max() <= 10


def test_a_stay_with_no_discharge_date_knows_no_dated_row():
    open_stay = {**THIS_STAY, "discharge_date": None}
    graph = build_graph(_history(), [open_stay])
    assert [len(graph[name].x) for name in ("admission", "lab", "prescription")] == [1, 0, 0]


def test_an_admission_of_an_unknown_patient_is_still_a_row():
    for patient_id in ("A-9999", None):
        admission = {**THIS_STAY, "patient_id": patient_id}
        graph = build_graph({**_history(), "admissions": [admission]}, [admission])
        assert graph["admission"].target.tolist() == [0]
        assert torch.isfinite(graph["patient"].x).all() and len(graph["patient"].x) == 1


def test_rows_that_name_no_patient_are_not_one_patients():
    admission = {**THIS_STAY, "patient_id": None}
    nobody = {
        "admissions": [admission, stay("A-X", date(2024, 1, 1), date(2024, 2, 20), patient_id=None)],
        "lab_panels": [lab("A-X1", None, date(2024, 1, 2), "HbA1c", 13.0, patient_id=None)],
        "prescriptions": [rx("A-X2", None, date(2024, 1, 2), patient_id=None)],
    }
    graph = build_graph({**_history(), **nobody}, [admission])
    assert [len(graph[name].x) for name in ("admission", "lab", "prescription")] == [1, 0, 0]


def test_no_admission_to_score_gives_an_empty_graph():
    graph = build_graph(_history(), [])
    assert len(graph["admission"].target) == 0
    for name, width in NODE_DIMS.items():
        assert tuple(graph[name].x.shape) == (0, width)


def test_tenant_of_takes_the_rows_of_exactly_one_clinic():
    cohort_a, cohort_b = make_cohort(n_patients=2), make_cohort("Clinic_B", n_patients=2)
    assert (tenant_of(cohort_a), tenant_of(cohort_b)) == ("Clinic_A", "Clinic_B")

    refused = [{table: [] for table in SCHEMA_COLUMNS}]
    for table in SCHEMA_COLUMNS:
        refused.append({**cohort_a, table: [*cohort_a[table], cohort_b[table][0]]})
        for tenant in (None, "SHARED", "clinic_a", "Clinic_C", ""):
            refused.append({**cohort_a, table: [{**cohort_a[table][0], "tenant_id": tenant}]})
    refused.append({t: [{**r, "tenant_id": "Clinic_C"} for r in rows] for t, rows in cohort_a.items()})
    for rows in refused:
        with pytest.raises(ValueError):
            tenant_of(rows)
