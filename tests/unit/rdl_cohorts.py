"""Small synthetic clinics for the readmission-model tests, in the row shape of SCHEMA_COLUMNS."""

import random
from datetime import date, timedelta

import numpy as np

from src.core.constants import BIOMARKER_UNITS, SCHEMA_COLUMNS, TENANT_PREFIX

# Mean lab value in an ordinary stay and in a sicker one.
LAB_MEANS = {
    "Hemoglobin": (14.0, 10.5),
    "WBC": (7.0, 11.5),
    "Glucose": (95.0, 160.0),
    "Creatinine": (1.0, 2.0),
    "HbA1c": (5.4, 8.0),
}


def row(table, tenant="Clinic_A", **values):
    return {**dict.fromkeys(SCHEMA_COLUMNS[table]), "tenant_id": tenant, **values}


def patient(number, tenant="Clinic_A", **values):
    defaults = {
        "patient_id": f"{TENANT_PREFIX[tenant]}-{number:04d}",
        "full_name": f"Synthetic patient {number}",
        "national_id": f"{10000000000 + number}",
        "birth_date": date(1950, 6, 15),
        "sex": "F",
        "phone": f"+90 {number:010d}",
    }
    return row("patients", tenant, **{**defaults, **values})


def stay(admission_id, admit, discharge, tenant="Clinic_A", **values):
    defaults = {
        "patient_id": f"{TENANT_PREFIX[tenant]}-0001",
        "diagnosis_code": "J18.9",
        "diagnosis": "Synthetic diagnosis",
        "readmitted_30d": False,
    }
    dates = {"admission_id": admission_id, "admit_date": admit, "discharge_date": discharge}
    return row("admissions", tenant, **{**defaults, **dates, **values})


def lab(panel_id, admission_id, taken_at, test_name, value, tenant="Clinic_A", **values):
    defaults = {"patient_id": f"{TENANT_PREFIX[tenant]}-0001", "unit": BIOMARKER_UNITS.get(test_name)}
    fields = {"panel_id": panel_id, "admission_id": admission_id, "taken_at": taken_at}
    result = {"test_name": test_name, "value": value}
    return row("lab_panels", tenant, **{**defaults, **fields, **result, **values})


def rx(rx_id, admission_id, start_date, drug="Metformin", tenant="Clinic_A", **values):
    defaults = {"patient_id": f"{TENANT_PREFIX[tenant]}-0001", "dose": "500 mg"}
    fields = {"rx_id": rx_id, "admission_id": admission_id, "start_date": start_date, "drug": drug}
    return row("prescriptions", tenant, **{**defaults, **fields, **values})


def joined(first, *others):
    """The tables of all the given cohorts, one after the other."""
    cohorts = (first, *others)
    return {table: [r for cohort in cohorts for r in cohort.get(table, [])] for table in SCHEMA_COLUMNS}


def relabelled(cohort, label):
    """The cohort with readmitted_30d of each admission set to label(admission)."""
    return {**cohort, "admissions": [{**r, "readmitted_30d": label(r)} for r in cohort["admissions"]]}


def make_cohort(tenant="Clinic_A", n_patients=60, reverse=False):
    """One clinic's tables: each patient has an ordinary stay and a sicker one.

    The sicker stay has worse labs, other codes and is longer. It is the readmitted one, for every eighth
    patient the other one is; `reverse` turns the labels of the whole clinic around.
    """
    rng = random.Random(f"{tenant} {n_patients}")
    tables = {table: [] for table in SCHEMA_COLUMNS}
    for number in range(1, n_patients + 1):
        born = date(1935, 1, 1) + timedelta(days=rng.randrange(18000))
        tables["patients"].append(patient(number, tenant, birth_date=born, sex=rng.choice("FM")))
        admit = date(2024, 1, 1) + timedelta(days=rng.randrange(200))
        sicker_stay = rng.randrange(2)
        for position in range(2):
            sicker = position == sicker_stay
            discharge = admit + timedelta(days=rng.randint(5, 14) if sicker else rng.randint(1, 8))
            readmitted = sicker ^ (number % 8 == 0) ^ reverse
            _add_stay(tables, rng, tenant, number, position, (admit, discharge), sicker, readmitted)
            admit = discharge + timedelta(days=rng.randint(60, 200))
    return tables


def _add_stay(tables, rng, tenant, number, position, dates, sicker, readmitted):
    patient_id = tables["patients"][-1]["patient_id"]
    stay_id = f"{TENANT_PREFIX[tenant]}-ADM-{number:04d}-{position}"
    code = rng.choice(["I50.9", "N18.4"] if sicker else ["J18.9", "S72.0"])
    details = {"patient_id": patient_id, "diagnosis_code": code, "readmitted_30d": readmitted}
    tables["admissions"].append(stay(stay_id, *dates, tenant, **details))
    for name, means in LAB_MEANS.items():
        value = round(rng.gauss(means[sicker], 0.7 * abs(means[1] - means[0])), 3)
        panel = lab(f"{stay_id}-{name}", stay_id, dates[0], name, value, tenant, patient_id=patient_id)
        tables["lab_panels"].append(panel)
    drug = "Furosemide" if sicker else "Metformin"
    given = rx(f"{stay_id}-RX", stay_id, dates[0], drug, tenant, patient_id=patient_id)
    tables["prescriptions"].append(given)


def quarter_split(patient_ids, seed):
    """Row indices of the train and the test side: a seeded quarter of the patients is on the test side."""
    patients = sorted(set(patient_ids))
    held_out = set(random.Random(seed).sample(patients, max(1, round(len(patients) / 4))))
    on_test = np.array([patient_id in held_out for patient_id in patient_ids])
    return np.flatnonzero(~on_test), np.flatnonzero(on_test)
