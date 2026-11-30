-- Clinical tables of AegisMed-4M. infra/postgres/init.sh runs this file as aegis_owner, which owns the tables.
-- Column order equals SCHEMA_COLUMNS in src/core/constants.py; tests/unit/test_contracts.py checks it.
--
-- Tenant isolation: every table carries tenant_id and forced row-level security. Every role, the table owner
-- included, reads and writes only rows whose tenant_id equals the session setting app.current_tenant, and no
-- rows while it is unset. Foreign keys include tenant_id, so a row can only point at a row of its own tenant.
-- aegis_app may only SELECT.

CREATE TABLE patients (
    patient_id  text PRIMARY KEY,
    tenant_id   text NOT NULL CHECK (tenant_id IN ('Clinic_A', 'Clinic_B')),
    full_name   text,
    national_id text,
    birth_date  date,
    sex         text,
    phone       text,
    UNIQUE (tenant_id, patient_id)
);

CREATE TABLE admissions (
    admission_id   text PRIMARY KEY,
    tenant_id      text NOT NULL CHECK (tenant_id IN ('Clinic_A', 'Clinic_B')),
    patient_id     text,
    admit_date     date,
    discharge_date date,
    diagnosis_code text,
    diagnosis      text,
    readmitted_30d boolean,
    UNIQUE (tenant_id, admission_id),
    FOREIGN KEY (tenant_id, patient_id) REFERENCES patients (tenant_id, patient_id)
);

CREATE TABLE lab_panels (
    panel_id     text PRIMARY KEY,
    tenant_id    text NOT NULL CHECK (tenant_id IN ('Clinic_A', 'Clinic_B')),
    patient_id   text,
    admission_id text,
    taken_at     date,
    test_name    text,
    value        double precision,
    unit         text,
    FOREIGN KEY (tenant_id, patient_id) REFERENCES patients (tenant_id, patient_id),
    FOREIGN KEY (tenant_id, admission_id) REFERENCES admissions (tenant_id, admission_id)
);

CREATE TABLE prescriptions (
    rx_id        text PRIMARY KEY,
    tenant_id    text NOT NULL CHECK (tenant_id IN ('Clinic_A', 'Clinic_B')),
    patient_id   text,
    admission_id text,
    drug         text,
    dose         text,
    start_date   date,
    FOREIGN KEY (tenant_id, patient_id) REFERENCES patients (tenant_id, patient_id),
    FOREIGN KEY (tenant_id, admission_id) REFERENCES admissions (tenant_id, admission_id)
);

ALTER TABLE patients ENABLE ROW LEVEL SECURITY;
ALTER TABLE patients FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON patients
    USING (tenant_id = current_setting('app.current_tenant', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant', true));

ALTER TABLE admissions ENABLE ROW LEVEL SECURITY;
ALTER TABLE admissions FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON admissions
    USING (tenant_id = current_setting('app.current_tenant', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant', true));

ALTER TABLE lab_panels ENABLE ROW LEVEL SECURITY;
ALTER TABLE lab_panels FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON lab_panels
    USING (tenant_id = current_setting('app.current_tenant', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant', true));

ALTER TABLE prescriptions ENABLE ROW LEVEL SECURITY;
ALTER TABLE prescriptions FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON prescriptions
    USING (tenant_id = current_setting('app.current_tenant', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant', true));

GRANT SELECT ON patients, admissions, lab_panels, prescriptions TO aegis_app;
