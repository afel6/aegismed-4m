"""Acceptance tests for M2: synthetic EHR cohorts, clinic protocols and the PubMedQA corpus.

The task card is docs/tasks/M2.md. Every test is a strict xfail while tests/acceptance/pending/M2 exists.
"""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest
from psycopg import sql

from src.core.constants import BIOMARKER_UNITS, SCHEMA_COLUMNS, SHARED, TENANT_PREFIX, TENANTS
from src.core.schemas import Document
from src.data.load_ehr_data import generate_cohort, generate_protocols, pubmedqa_to_documents, seed_database

pytestmark = pytest.mark.member("M2")

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBMEDQA_SAMPLE = REPO_ROOT / "tests" / "fixtures" / "pubmedqa_sample.json"

N_PATIENTS = 400
N_SMALL = 30
SEED = 42
DEFAULT_PROTOCOLS = 6
READMISSION_RATE_MIN = 0.08
READMISSION_RATE_MAX = 0.35
NATIONAL_ID = re.compile(r"[1-9][0-9]{10}")
# Columns holding a row id; every id starts with the clinic's prefix ("A-" or "B-").
ID_COLUMNS = ("patient_id", "admission_id", "panel_id", "rx_id")
# On Windows a refused connection is only noticed when this runs out: a stopped database fails, not hangs.
CONNECT_TIMEOUT_S = 10
# Only catches a hang: starting an interpreter and generating a small cohort takes seconds.
NEW_PROCESS_TIMEOUT_S = 120
NEW_PROCESS_SCRIPT = (
    "import json, sys\n"
    "from src.data.load_ehr_data import generate_cohort\n"
    "cohort = generate_cohort(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))\n"
    "sys.stdout.write(json.dumps(cohort, default=str))\n"
)


@pytest.fixture(scope="module")
def cohorts():
    return {tenant: generate_cohort(tenant, N_PATIENTS, SEED) for tenant in TENANTS}


def _id_columns(table):
    return [column for column in SCHEMA_COLUMNS[table] if column in ID_COLUMNS]


def _primary_keys(cohort, table):
    key = SCHEMA_COLUMNS[table][0]
    return [row[key] for row in cohort[table]]


def _cohort_json_in_new_process(tenant, n_patients, seed):
    """Runs generate_cohort in a fresh interpreter whose string-hash seed differs from this one's."""
    hash_seed = "2" if os.environ.get("PYTHONHASHSEED") == "1" else "1"
    result = subprocess.run(
        [sys.executable, "-c", NEW_PROCESS_SCRIPT, tenant, str(n_patients), str(seed)],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        capture_output=True,
        text=True,
        timeout=NEW_PROCESS_TIMEOUT_S,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _passes_tc_checksum(national_id):
    if not isinstance(national_id, str) or not NATIONAL_ID.fullmatch(national_id):
        return False
    d = [int(char) for char in national_id]
    odd_sum = d[0] + d[2] + d[4] + d[6] + d[8]
    even_sum = d[1] + d[3] + d[5] + d[7]
    return d[9] == (odd_sum * 7 - even_sum) % 10 and d[10] == sum(d[:10]) % 10


def test_tables_and_column_order(cohorts):
    for tenant, cohort in cohorts.items():
        assert list(cohort) == list(SCHEMA_COLUMNS)
        assert len(cohort["patients"]) == N_PATIENTS
        for table, columns in SCHEMA_COLUMNS.items():
            assert cohort[table], f"{tenant}: {table} has no rows"
            for row in cohort[table]:
                assert list(row) == columns


def test_deterministic_seed():
    first = generate_cohort("Clinic_A", N_SMALL, SEED)

    assert generate_cohort("Clinic_A", N_SMALL, SEED) == first
    assert generate_cohort("Clinic_A", N_SMALL, SEED + 1) != first
    assert _cohort_json_in_new_process("Clinic_A", N_SMALL, SEED) == json.dumps(first, default=str)


def test_ids_prefixed_and_disjoint(cohorts):
    for tenant, cohort in cohorts.items():
        prefix = f"{TENANT_PREFIX[tenant]}-"
        patient_ids = sorted(_primary_keys(cohort, "patients"))
        assert patient_ids == [f"{prefix}{number:04d}" for number in range(1, N_PATIENTS + 1)]
        for table in SCHEMA_COLUMNS:
            key = SCHEMA_COLUMNS[table][0]
            for row in cohort[table]:
                assert row["tenant_id"] == tenant
                assert isinstance(row[key], str), f"{table}.{key} must be a string id"
                for column in _id_columns(table):
                    assert row[column] is None or row[column].startswith(prefix), (table, column, row[column])

    for table in SCHEMA_COLUMNS:
        ids_a = set(_primary_keys(cohorts["Clinic_A"], table))
        ids_b = set(_primary_keys(cohorts["Clinic_B"], table))
        assert ids_a.isdisjoint(ids_b), table

    national_ids_a = {row["national_id"] for row in cohorts["Clinic_A"]["patients"]}
    national_ids_b = {row["national_id"] for row in cohorts["Clinic_B"]["patients"]}
    assert national_ids_a.isdisjoint(national_ids_b), "a national_id appears in both clinics"


def test_referential_integrity(cohorts):
    for cohort in cohorts.values():
        for table in SCHEMA_COLUMNS:
            keys = _primary_keys(cohort, table)
            assert len(set(keys)) == len(keys), f"{table} has a repeated primary key"
        patient_ids = set(_primary_keys(cohort, "patients"))
        admission_patient = {row["admission_id"]: row["patient_id"] for row in cohort["admissions"]}
        assert set(admission_patient.values()) <= patient_ids
        for table in ("lab_panels", "prescriptions"):
            for row in cohort[table]:
                assert row["patient_id"] in patient_ids, (table, row)
                admission_id = row["admission_id"]
                if admission_id is not None:
                    assert admission_patient.get(admission_id) == row["patient_id"], (table, row)


def test_readmission_rate_between_8_and_35_percent(cohorts):
    for tenant, cohort in cohorts.items():
        flags = [row["readmitted_30d"] for row in cohort["admissions"]]
        assert all(isinstance(flag, bool) for flag in flags), "readmitted_30d must be a bool"

        rate = sum(flags) / len(flags)

        assert READMISSION_RATE_MIN <= rate <= READMISSION_RATE_MAX, f"{tenant}: {rate:.3f}"


def test_lab_names_and_units_match_contract(cohorts):
    for cohort in cohorts.values():
        labs = cohort["lab_panels"]
        assert {row["test_name"] for row in labs} == set(BIOMARKER_UNITS)
        for row in labs:
            assert row["unit"] == BIOMARKER_UNITS[row["test_name"]], row
            assert isinstance(row["value"], float) and math.isfinite(row["value"]), row


def test_national_ids_pass_tc_checksum(cohorts):
    for cohort in cohorts.values():
        national_ids = [row["national_id"] for row in cohort["patients"]]

        failing = [national_id for national_id in national_ids if not _passes_tc_checksum(national_id)]

        assert failing == []


def test_protocols_scoped_to_tenant():
    texts = {}
    for tenant in TENANTS:
        prefix = TENANT_PREFIX[tenant]

        docs = generate_protocols(tenant)

        assert all(isinstance(doc, Document) for doc in docs)
        expected_ids = [f"{prefix}-PROT-{i:02d}" for i in range(1, DEFAULT_PROTOCOLS + 1)]
        assert [doc.doc_id for doc in docs] == expected_ids
        for doc in docs:
            assert doc.tenant_id == tenant
            assert doc.title.strip() and doc.text.strip() and doc.source.strip(), doc.doc_id
        texts[tenant] = {doc.text for doc in docs}

    assert texts["Clinic_A"].isdisjoint(texts["Clinic_B"])
    three = generate_protocols("Clinic_B", n_docs=3)
    assert [doc.doc_id for doc in three] == ["B-PROT-01", "B-PROT-02", "B-PROT-03"]


def test_pubmedqa_documents_shared_scope():
    records = json.loads(PUBMEDQA_SAMPLE.read_text(encoding="utf-8"))

    docs = pubmedqa_to_documents(records)

    assert all(isinstance(doc, Document) for doc in docs)
    assert [doc.doc_id for doc in docs] == ["PMQA-10000001", "PMQA-10000002", "PMQA-10000003"]
    for doc, record in zip(docs, records, strict=True):
        assert doc.tenant_id == SHARED
        assert doc.title.strip() and doc.source.strip(), doc.doc_id
        for paragraph in record["context"]:
            assert paragraph in doc.text, (doc.doc_id, paragraph)


def _connect(url, tenant=None):
    conn = psycopg.connect(url, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)
    if tenant is not None:
        conn.execute("SELECT set_config('app.current_tenant', %s, false)", (tenant,))
    return conn


def _empty_clinical_tables(owner_url):
    tables = sql.SQL(", ").join(sql.Identifier(table) for table in SCHEMA_COLUMNS)
    with _connect(owner_url) as conn:
        conn.execute(sql.SQL("TRUNCATE {}").format(tables))


@pytest.fixture
def empty_database(pg_owner_url):
    """Empties the four clinical tables of both clinics before and after the test."""
    _empty_clinical_tables(pg_owner_url)
    yield
    _empty_clinical_tables(pg_owner_url)


@pytest.mark.integration
def test_seed_database_counts_and_isolation(pg_owner_url, pg_app_url, empty_database):
    cohorts = {tenant: generate_cohort(tenant, N_SMALL, SEED) for tenant in TENANTS}

    counts = seed_database(pg_owner_url, cohorts)

    expected = {table: sum(len(cohort[table]) for cohort in cohorts.values()) for table in SCHEMA_COLUMNS}
    assert counts == expected
    for tenant, cohort in cohorts.items():
        with _connect(pg_app_url, tenant) as conn:
            for table, columns in SCHEMA_COLUMNS.items():
                query = sql.SQL("SELECT {} FROM {}").format(sql.Identifier(columns[0]), sql.Identifier(table))
                stored = {key for (key,) in conn.execute(query).fetchall()}

                assert stored == set(_primary_keys(cohort, table)), (tenant, table)
