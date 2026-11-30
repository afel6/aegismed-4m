"""Shared constants: tenants, biomarkers and the database column layout."""

TENANTS: tuple[str, ...] = ("Clinic_A", "Clinic_B")
SHARED = "SHARED"

TENANT_PREFIX = {"Clinic_A": "A", "Clinic_B": "B"}
TENANT_NAMES = {"Clinic_A": "İstinye University Hospital", "Clinic_B": "Ankara Research Clinic"}

BIOMARKER_UNITS = {
    "Hemoglobin": "g/dL",
    "WBC": "10^3/uL",
    "Glucose": "mg/dL",
    "Creatinine": "mg/dL",
    "HbA1c": "%",
}
REF_RANGES = {
    "Hemoglobin": (12.0, 17.5),
    "WBC": (4.0, 11.0),
    "Glucose": (70.0, 99.0),
    "Creatinine": (0.6, 1.3),
    "HbA1c": (4.0, 5.6),
}

# Must equal the column order of each table in src/data/schema.sql.
SCHEMA_COLUMNS = {
    "patients": ["patient_id", "tenant_id", "full_name", "national_id", "birth_date", "sex", "phone"],
    "admissions": [
        "admission_id",
        "tenant_id",
        "patient_id",
        "admit_date",
        "discharge_date",
        "diagnosis_code",
        "diagnosis",
        "readmitted_30d",
    ],
    "lab_panels": [
        "panel_id",
        "tenant_id",
        "patient_id",
        "admission_id",
        "taken_at",
        "test_name",
        "value",
        "unit",
    ],
    "prescriptions": ["rx_id", "tenant_id", "patient_id", "admission_id", "drug", "dose", "start_date"],
}
