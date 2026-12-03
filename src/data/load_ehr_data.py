"""Synthetic EHR cohorts, clinic protocols and the shared PubMedQA corpus for AegisMed-4M.

Owner: M2. What each function must do, and the acceptance tests that check it, are in docs/tasks/M2.md.
Run as: python -m src.data.load_ehr_data --patients 400 --seed 42

Every record here is invented. One random generator per (clinic, seed) produces all values, dates count from a
fixed anchor date and choices come from lists, so the same arguments give the same rows in every process.
"""

import argparse
import math
import os
import random
import re
import sys
from datetime import date, timedelta

import psycopg
from psycopg import sql

from src.core.constants import (
    BIOMARKER_UNITS,
    REF_RANGES,
    SCHEMA_COLUMNS,
    SHARED,
    TENANT_NAMES,
    TENANT_PREFIX,
    TENANTS,
)
from src.core.errors import AegisError
from src.core.schemas import Document, TenantID

# Fixed anchor so that output never depends on today's date.
ANCHOR_DATE = date(2026, 1, 1)
CONNECT_TIMEOUT_S = 10

# Disjoint first digits of the national id keep the two clinics' cohorts apart (no person in both).
NATIONAL_ID_FIRST_DIGITS = {"Clinic_A": (1, 2, 3, 4), "Clinic_B": (5, 6, 7, 8, 9)}

FIRST_NAMES_F = ["Ayşe", "Fatma", "Zeynep", "Elif", "Emine", "Merve", "Hatice", "Esra", "Selin", "Deniz"]
FIRST_NAMES_M = ["Mehmet", "Mustafa", "Ahmet", "Ali", "Hüseyin", "Emre", "Murat", "Burak", "Can", "Kerem"]
LAST_NAMES = [
    "Yılmaz",
    "Kaya",
    "Demir",
    "Şahin",
    "Çelik",
    "Yıldız",
    "Aydın",
    "Öztürk",
    "Arslan",
    "Doğan",
    "Kılıç",
    "Aslan",
    "Koç",
    "Kurt",
    "Özdemir",
]

# code, name, base readmission weight, lab shifts (multiplier on the reference midpoint), drugs.
DIAGNOSES = [
    (
        "E11.9",
        "Type 2 diabetes mellitus",
        0.4,
        {"Glucose": 1.6, "HbA1c": 1.5},
        [("Metformin", "1000 mg twice daily"), ("Insulin glargine", "20 units daily")],
    ),
    (
        "I50.9",
        "Heart failure",
        0.9,
        {"Creatinine": 1.3},
        [("Furosemide", "40 mg daily"), ("Bisoprolol", "5 mg daily")],
    ),
    (
        "N18.3",
        "Chronic kidney disease, stage 3",
        0.7,
        {"Creatinine": 1.9, "Hemoglobin": 0.85},
        [("Ramipril", "5 mg daily"), ("Calcium acetate", "667 mg with meals")],
    ),
    (
        "J18.9",
        "Pneumonia",
        0.2,
        {"WBC": 1.8},
        [("Amoxicillin-clavulanate", "875/125 mg twice daily"), ("Paracetamol", "500 mg as needed")],
    ),
    (
        "J44.1",
        "COPD with acute exacerbation",
        0.6,
        {"WBC": 1.3},
        [("Prednisolone", "40 mg daily for 5 days"), ("Salbutamol inhaler", "2 puffs as needed")],
    ),
    (
        "D50.9",
        "Iron deficiency anaemia",
        -0.2,
        {"Hemoglobin": 0.7},
        [("Ferrous sulfate", "200 mg twice daily")],
    ),
    ("I10", "Essential hypertension", -0.3, {}, [("Amlodipine", "5 mg daily")]),
    (
        "K35.80",
        "Acute appendicitis",
        -0.8,
        {"WBC": 1.5},
        [("Ceftriaxone", "1 g daily"), ("Metronidazole", "500 mg three times daily")],
    ),
]

# Each clinic keeps its own protocol topics; the clinic name in every text keeps the two sets disjoint.
PROTOCOL_TOPICS = {
    "Clinic_A": [
        (
            "Sepsis recognition and first-hour bundle",
            "Screen every emergency admission with qSOFA. When two or more criteria are met, draw blood "
            "cultures, "
            "measure lactate and give broad-spectrum antibiotics within one hour. Reassess lactate after "
            "two hours.",
        ),
        (
            "Inpatient hyperglycaemia management",
            "Check capillary glucose before meals and at bedtime. Keep glucose between 140 and 180 mg/dL. "
            "Use basal-bolus insulin rather than sliding scale alone, and record HbA1c on admission if not "
            "done "
            "in the last three months.",
        ),
        (
            "Community-acquired pneumonia pathway",
            "Score severity with CURB-65. Score 0-1: oral amoxicillin at home. Score 2: admit and give "
            "amoxicillin-clavulanate. Score 3 or more: consider intensive care review. Repeat WBC on day "
            "three.",
        ),
        (
            "Discharge planning to prevent readmission",
            "Start discharge planning on day one. Reconcile medicines, book a follow-up within seven days "
            "for "
            "patients with heart failure or COPD, and phone every high-risk patient 48 hours after "
            "discharge.",
        ),
        (
            "Anaemia work-up on the medical ward",
            "Investigate haemoglobin below 12 g/dL in women and 13 g/dL in men with ferritin, B12 and "
            "folate. "
            "Transfuse only below 7 g/dL unless the patient has active cardiac disease.",
        ),
        (
            "Contrast use in reduced kidney function",
            "Check creatinine within seven days before contrast imaging. If eGFR is below 30, discuss "
            "alternatives "
            "with radiology, hold metformin for 48 hours and hydrate with isotonic saline.",
        ),
        (
            "Falls prevention for older inpatients",
            "Assess falls risk within six hours of admission for every patient aged 65 or over. Review "
            "sedating "
            "medicines, keep the bed low and provide non-slip footwear.",
        ),
        (
            "Venous thromboembolism prophylaxis",
            "Assess VTE and bleeding risk on admission and after 24 hours. Give low-molecular-weight heparin "
            "unless contraindicated; adjust the dose when creatinine clearance is below 30 mL/min.",
        ),
    ],
    "Clinic_B": [
        (
            "Heart failure titration clinic",
            "See patients two weeks after a heart failure admission. Titrate beta-blocker and ACE inhibitor "
            "doses every two weeks to target, checking creatinine and potassium before each increase.",
        ),
        (
            "Chronic kidney disease follow-up schedule",
            "Stage 3 patients: creatinine and urine albumin every six months. Refer to nephrology when eGFR "
            "falls by more than 25 percent in a year or haemoglobin stays below 10 g/dL.",
        ),
        (
            "COPD exacerbation action plan",
            "Give every COPD patient a written action plan. A five-day prednisolone course and a rescue "
            "antibiotic "
            "start when sputum colour and breathlessness worsen together. Review inhaler technique at each "
            "visit.",
        ),
        (
            "Diabetes research cohort monitoring",
            "Enrolled participants have HbA1c every three months and fasting glucose at each visit. Report "
            "an "
            "HbA1c above 10 percent to the study physician within one working day.",
        ),
        (
            "Informed consent for research participants",
            "Obtain written consent before any study procedure. Give the participant the information sheet "
            "at "
            "least 24 hours earlier and record the version number of the consent form used.",
        ),
        (
            "Laboratory sample handling",
            "Label every tube with the participant study code, never the name. Centrifuge serum samples "
            "within "
            "two hours and store aliquots at minus 80 degrees Celsius.",
        ),
        (
            "Hypertension clinic targets",
            "Aim for clinic blood pressure below 130/80 mmHg. Confirm raised readings with home monitoring "
            "before adding a second agent; check creatinine two weeks after starting an ACE inhibitor.",
        ),
        (
            "Adverse event reporting in studies",
            "Report serious adverse events to the sponsor within 24 hours. Record every adverse event, its "
            "severity and its relation to the study drug in the case report form.",
        ),
    ],
}


def _rng(tenant_id: str, seed: int, purpose: str) -> random.Random:
    # A string seed is hashed with SHA-512 by random.Random, so it does not depend on PYTHONHASHSEED.
    return random.Random(f"aegismed|{purpose}|{tenant_id}|{seed}")


def _tc_national_id(rng: random.Random, first_digits: tuple[int, ...]) -> str:
    """A random 11-digit number that passes the Turkish identity number checksum."""
    d = [rng.choice(first_digits)] + [rng.randint(0, 9) for _ in range(8)]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d.append(d10)
    d.append(sum(d) % 10)
    return "".join(str(x) for x in d)


def _phone(rng: random.Random) -> str:
    return f"+90 5{rng.randint(30, 59)} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"


def _lab_value(rng: random.Random, test_name: str, shift: float) -> float:
    low, high = REF_RANGES[test_name]
    mid = (low + high) / 2
    spread = (high - low) / 4
    value = rng.gauss(mid * shift, spread * max(shift, 1.0))
    return float(round(max(value, low * 0.3), 2))


# Readmission risk: a logistic score. Each lab threshold below adds its weight to the logit when crossed.
READMISSION_BASE_LOGIT = -2.4
READMISSION_AGE_PIVOT = 60
READMISSION_PER_YEAR_OF_AGE = 0.03
READMISSION_PER_PRIOR_ADMISSION = 0.35
HIGH_HBA1C_PERCENT = 7.0
HIGH_CREATININE_MG_DL = 1.5
LOW_HEMOGLOBIN_G_DL = 10.0
HIGH_WBC_10E3_UL = 12.0
HIGH_HBA1C_WEIGHT = 0.4
HIGH_CREATININE_WEIGHT = 0.5
LOW_HEMOGLOBIN_WEIGHT = 0.4
HIGH_WBC_WEIGHT = 0.2


def _readmission_probability(age: int, weight: float, labs: dict[str, float], prior: int) -> float:
    """Logistic risk from age, diagnosis and labs: gives the readmission model real signal to learn."""
    logit = (
        READMISSION_BASE_LOGIT
        + READMISSION_PER_YEAR_OF_AGE * (age - READMISSION_AGE_PIVOT)
        + weight
        + READMISSION_PER_PRIOR_ADMISSION * prior
    )
    if labs["HbA1c"] > HIGH_HBA1C_PERCENT:
        logit += HIGH_HBA1C_WEIGHT
    if labs["Creatinine"] > HIGH_CREATININE_MG_DL:
        logit += HIGH_CREATININE_WEIGHT
    if labs["Hemoglobin"] < LOW_HEMOGLOBIN_G_DL:
        logit += LOW_HEMOGLOBIN_WEIGHT
    if labs["WBC"] > HIGH_WBC_10E3_UL:
        logit += HIGH_WBC_WEIGHT
    return 1.0 / (1.0 + math.exp(-logit))


def _row(table: str, **values) -> dict:
    """A row whose keys follow SCHEMA_COLUMNS[table] exactly, in order."""
    return {column: values[column] for column in SCHEMA_COLUMNS[table]}


class _CohortBuilder:
    """Builds one clinic's four tables, one patient at a time, from a single seeded generator."""

    def __init__(self, tenant_id: TenantID, seed: int) -> None:
        self.rng = _rng(tenant_id, seed, "cohort")
        self.tenant_id = tenant_id
        self.prefix = TENANT_PREFIX[tenant_id]
        self.tables: dict[str, list[dict]] = {table: [] for table in SCHEMA_COLUMNS}
        self.used_national_ids: set[str] = set()  # membership only; never iterated, so order does not matter
        self.counts = {"admissions": 0, "lab_panels": 0, "prescriptions": 0}

    def _next_id(self, table: str, label: str, width: int) -> str:
        self.counts[table] += 1
        return f"{self.prefix}-{label}-{self.counts[table]:0{width}d}"

    def _add(self, table: str, **values) -> None:
        self.tables[table].append(_row(table, tenant_id=self.tenant_id, **values))

    def _unique_national_id(self) -> str:
        first_digits = NATIONAL_ID_FIRST_DIGITS[self.tenant_id]
        national_id = _tc_national_id(self.rng, first_digits)
        while national_id in self.used_national_ids:
            national_id = _tc_national_id(self.rng, first_digits)
        self.used_national_ids.add(national_id)
        return national_id

    def add_patient(self, number: int) -> None:
        rng = self.rng
        patient_id = f"{self.prefix}-{number:04d}"
        sex = rng.choice(["F", "M"])
        first = rng.choice(FIRST_NAMES_F if sex == "F" else FIRST_NAMES_M)
        age = rng.randint(18, 92)
        birth_date = ANCHOR_DATE - timedelta(days=age * 365 + rng.randint(0, 364))
        national_id = self._unique_national_id()
        self._add(
            "patients",
            patient_id=patient_id,
            full_name=f"{first} {rng.choice(LAST_NAMES)}",
            national_id=national_id,
            birth_date=birth_date,
            sex=sex,
            phone=_phone(rng),
        )
        # Each patient has one main condition; older patients are admitted more often.
        diagnosis = rng.choice(DIAGNOSES)
        visits = 1 + (rng.random() < 0.35) + (age > 70 and rng.random() < 0.3)
        admit_date = ANCHOR_DATE - timedelta(days=rng.randint(120, 720))
        for prior in range(visits):
            admit_date = self._add_admission(patient_id, age, diagnosis, admit_date, prior)
        # Some patients also have an outpatient check-up with no admission.
        if rng.random() < 0.2:
            taken_at = admit_date + timedelta(days=rng.randint(30, 90))
            self._add_labs(patient_id, None, taken_at, diagnosis[3])

    def _add_admission(
        self, patient_id: str, age: int, diagnosis: tuple, admit_date: date, prior: int
    ) -> date:
        """Adds one stay with its labs and prescriptions; returns the date of the patient's next admission."""
        code, name, weight, shifts, drugs = diagnosis
        admission_id = self._next_id("admissions", "ADM", 5)
        discharge_date = admit_date + timedelta(days=self.rng.randint(1, 12))
        labs = self._add_labs(patient_id, admission_id, admit_date, shifts)
        readmitted = self.rng.random() < _readmission_probability(age, weight, labs, prior)
        self._add(
            "admissions",
            admission_id=admission_id,
            patient_id=patient_id,
            admit_date=admit_date,
            discharge_date=discharge_date,
            diagnosis_code=code,
            diagnosis=name,
            readmitted_30d=bool(readmitted),
        )
        for drug, dose in drugs[: self.rng.randint(1, len(drugs))]:
            self._add(
                "prescriptions",
                rx_id=self._next_id("prescriptions", "RX", 6),
                patient_id=patient_id,
                admission_id=admission_id,
                drug=drug,
                dose=dose,
                start_date=discharge_date,
            )
        # The gap sets the date of the patient's next admission, if there is one: under 30 days after a stay
        # marked readmitted, months later otherwise. A last admission can be marked readmitted with no later
        # stay in the cohort: the label is drawn from the risk score, not from the dates.
        gap = self.rng.randint(3, 29) if readmitted else self.rng.randint(45, 200)
        return discharge_date + timedelta(days=gap)

    def _add_labs(
        self, patient_id: str, admission_id: str | None, taken_at: date, shifts: dict
    ) -> dict[str, float]:
        """Adds one value per biomarker and returns them by test name."""
        labs: dict[str, float] = {}
        for test_name in BIOMARKER_UNITS:
            labs[test_name] = _lab_value(self.rng, test_name, shifts.get(test_name, 1.0))
            self._add(
                "lab_panels",
                panel_id=self._next_id("lab_panels", "LAB", 6),
                patient_id=patient_id,
                admission_id=admission_id,
                taken_at=taken_at,
                test_name=test_name,
                value=labs[test_name],
                unit=BIOMARKER_UNITS[test_name],
            )
        return labs


def generate_cohort(tenant_id: TenantID, n_patients: int, seed: int) -> dict[str, list[dict]]:
    """One clinic's synthetic EHR: n_patients patients with admissions, lab panels and prescriptions.

    Keys are the tables of SCHEMA_COLUMNS; the same arguments give the same rows in every process.
    """
    builder = _CohortBuilder(tenant_id, seed)
    for number in range(1, n_patients + 1):
        builder.add_patient(number)
    return builder.tables


def generate_protocols(tenant_id: TenantID, n_docs: int = 6) -> list[Document]:
    """The clinic's own protocol documents, doc_id f"{prefix}-PROT-{i:02d}" from 01."""
    prefix = TENANT_PREFIX[tenant_id]
    clinic = TENANT_NAMES[tenant_id]
    topics = PROTOCOL_TOPICS[tenant_id]
    docs = []
    for i in range(1, n_docs + 1):
        title, body = topics[(i - 1) % len(topics)]
        edition = (i - 1) // len(topics) + 1
        doc_id = f"{prefix}-PROT-{i:02d}"
        text = f"{clinic} protocol {doc_id} (edition {edition}): {title}.\n\n{body}"
        docs.append(
            Document(
                doc_id=doc_id,
                tenant_id=tenant_id,
                title=title,
                text=text,
                source=f"{clinic} internal protocol {doc_id}",
            )
        )
    return docs


def pubmedqa_to_documents(records: list[dict]) -> list[Document]:
    """One SHARED Document per PubMedQA record, doc_id f"PMQA-{pubid}"."""
    docs = []
    for record in records:
        pubid = record["pubid"]
        parts = [*record["context"], record.get("long_answer") or ""]
        docs.append(
            Document(
                doc_id=f"PMQA-{pubid}",
                tenant_id=SHARED,
                title=record["question"],
                text="\n\n".join(part for part in parts if part),
                source=f"PubMed {pubid}",
            )
        )
    return docs


def load_pubmedqa(n: int = 1000) -> list[dict]:
    """The first n records of Hugging Face qiaojin/PubMedQA (pqa_labeled), context as a list[str]."""
    from datasets import load_dataset  # imported here: heavy, and only this function needs the network

    rows = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split=f"train[:{n}]")
    return [
        {
            "pubid": row["pubid"],
            "question": row["question"],
            "context": list(row["context"]["contexts"]),
            "long_answer": row["long_answer"],
            "final_decision": row["final_decision"],
        }
        for row in rows
    ]


class DatabaseSeedError(AegisError):
    """Seeding the database failed; the message is one line that says why."""


_DATABASE_URL = re.compile(r"postgres(?:ql)?(?:\+\w+)?://\S+", re.IGNORECASE)
_PASSWORD_SETTING = re.compile(r"password=\S+", re.IGNORECASE)


def _one_line(error: Exception) -> str:
    """The first non-empty line of an error's message, with any database URL or password taken out.

    Falls back to the error's class name when the message is empty.
    """
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    if not lines:
        return type(error).__name__
    line = _DATABASE_URL.sub("<database URL>", lines[0])
    return _PASSWORD_SETTING.sub("password=<hidden>", line)


def _insert_cohort(cur: psycopg.Cursor, tenant_id: TenantID, cohort: dict[str, list[dict]]) -> dict[str, int]:
    """Replaces one clinic's rows: deletes them (children first), then inserts the cohort (parents first)."""
    # Row-level security admits only rows of the clinic named here, for this transaction.
    cur.execute("SELECT set_config('app.current_tenant', %s, true)", (tenant_id,))
    for table in reversed(list(SCHEMA_COLUMNS)):
        delete = sql.SQL("DELETE FROM {} WHERE tenant_id = %s").format(sql.Identifier(table))
        cur.execute(delete, (tenant_id,))
    counts = {}
    for table, columns in SCHEMA_COLUMNS.items():
        rows = cohort[table]
        insert = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(table),
            sql.SQL(", ").join(sql.Identifier(column) for column in columns),
            sql.SQL(", ").join(sql.Placeholder() for _ in columns),
        )
        if rows:
            cur.executemany(insert, [tuple(row[column] for column in columns) for row in rows])
        counts[table] = len(rows)
    return counts


def seed_database(owner_url: str, cohorts: dict[TenantID, dict[str, list[dict]]]) -> dict[str, int]:
    """Inserts every clinic's cohort with app.current_tenant set to that clinic; returns rows per table.

    A rerun replaces the clinic's rows. Any database error is raised as a DatabaseSeedError with a one-line
    message; a clinic whose insert fails is rolled back as a whole.
    """
    counts = {table: 0 for table in SCHEMA_COLUMNS}
    try:
        with psycopg.connect(owner_url, connect_timeout=CONNECT_TIMEOUT_S) as conn:
            for tenant_id, cohort in cohorts.items():
                with conn.transaction(), conn.cursor() as cur:
                    for table, count in _insert_cohort(cur, tenant_id, cohort).items():
                        counts[table] += count
    except psycopg.OperationalError as error:
        raise DatabaseSeedError(f"cannot reach the database: {_one_line(error)}") from error
    except psycopg.Error as error:
        raise DatabaseSeedError(f"the database refused the data: {_one_line(error)}") from error
    return counts


def main() -> None:
    """CLI: generate both clinics' cohorts and seed the database at POSTGRES_OWNER_URL."""
    parser = argparse.ArgumentParser(description="Seed the AegisMed-4M database with synthetic EHR data.")
    parser.add_argument("--patients", type=int, default=400, help="patients per clinic (default 400)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    args = parser.parse_args()
    if args.patients < 1:
        print(f"error: --patients must be at least 1, got {args.patients}", file=sys.stderr)
        sys.exit(1)

    owner_url = os.environ.get("POSTGRES_OWNER_URL")
    if not owner_url:
        print("error: POSTGRES_OWNER_URL is not set (copy it from .env)", file=sys.stderr)
        sys.exit(1)

    cohorts = {tenant: generate_cohort(tenant, args.patients, args.seed) for tenant in TENANTS}
    try:
        counts = seed_database(owner_url, cohorts)
    except DatabaseSeedError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
    except (
        psycopg.Error
    ) as error:  # seed_database wraps these; kept so no database error ever prints a traceback
        print(f"error: database error: {_one_line(error)}", file=sys.stderr)
        sys.exit(1)

    for table, count in counts.items():
        print(f"{table}: {count} rows")


if __name__ == "__main__":
    main()
