# Section 5.1 — Data

The system uses three kinds of data: synthetic patient records for each clinic, each clinic's own protocol documents,
and a shared corpus of published medical literature. All of it is produced or loaded by
`src/data/load_ehr_data.py`.

## 5.1.1 Synthetic electronic health records

No real patient data is used anywhere in the project. Instead, a generator creates a separate synthetic cohort for each
clinic. Each cohort has four tables, matching the database schema in `src/data/schema.sql`:

| Table | What a row holds | Main columns |
|---|---|---|
| `patients` | One patient | `patient_id`, `full_name`, `national_id`, `birth_date`, `sex`, `phone` |
| `admissions` | One hospital stay | `admission_id`, `patient_id`, `admit_date`, `discharge_date`, `diagnosis_code`, `diagnosis`, `readmitted_30d` |
| `lab_panels` | One lab result | `panel_id`, `patient_id`, `admission_id`, `taken_at`, `test_name`, `value`, `unit` |
| `prescriptions` | One prescribed drug | `rx_id`, `patient_id`, `admission_id`, `drug`, `dose`, `start_date` |

Every row also carries `tenant_id`, the clinic it belongs to.

Figure 5.1 shows how the tables link. A patient has one or more admissions. Lab panels and prescriptions always
belong to a patient and usually to one of that patient's admissions; an outpatient lab check has no admission. Every
link also includes `tenant_id`, so a row can only point at rows of the same clinic.

```mermaid
erDiagram
    patients ||--|{ admissions : "has"
    patients ||--o{ lab_panels : "has"
    patients ||--o{ prescriptions : "has"
    admissions |o--o{ lab_panels : "during (optional)"
    admissions |o--o{ prescriptions : "after"

    patients {
        text patient_id PK "A-0001 / B-0001"
        text tenant_id "Clinic_A / Clinic_B"
        text full_name
        text national_id "Turkish ID checksum"
        date birth_date
        text sex
        text phone
    }
    admissions {
        text admission_id PK "A-ADM-00001"
        text tenant_id
        text patient_id FK
        date admit_date
        date discharge_date
        text diagnosis_code "ICD-10"
        text diagnosis
        boolean readmitted_30d "label"
    }
    lab_panels {
        text panel_id PK "A-LAB-000001"
        text tenant_id
        text patient_id FK
        text admission_id FK "may be empty"
        date taken_at
        text test_name "5 biomarkers"
        float value
        text unit
    }
    prescriptions {
        text rx_id PK "A-RX-000001"
        text tenant_id
        text patient_id FK
        text admission_id FK
        text drug
        text dose
        date start_date
    }
```

*Figure 5.1 — The four synthetic EHR tables and their links (entity–relationship diagram).*

**How the values are generated.** Each patient gets a Turkish name, an age between 18 and 92, a phone number and one
main condition chosen from a fixed list (for example type 2 diabetes, heart failure, chronic kidney disease, pneumonia,
COPD, anaemia, hypertension and appendicitis). Each condition comes with matching ICD-10 codes and typical drugs.
Patients have one or more admissions; older patients are more likely to be admitted again. For every admission, five
lab values are recorded: haemoglobin, white blood cell count, glucose, creatinine and HbA1c. Values are drawn around
the normal reference ranges in `src/core/constants.py` and shifted by the condition, so a diabetic patient tends to
have high glucose and HbA1c, and a kidney patient high creatinine and lower haemoglobin. Some patients also have an
outpatient lab check that is not linked to any admission.

**How readmission labels are generated.** The `readmitted_30d` label is not random noise. For every admission, a risk
score is computed from the patient's age, their diagnosis, how many earlier admissions they had and their lab values
(for example HbA1c above 7 %, creatinine above 1.5 mg/dL or haemoglobin below 10 g/dL all increase the risk). The
label is then drawn from that risk, which gives the readmission model real patterns to learn. The acceptance test
checks only that, with 400 patients per clinic and seed 42, the share of admissions marked readmitted lies between
8 % and 35 % in each clinic.

**Seeding and determinism.** The generator is fully reproducible. All random values come from one random number
generator seeded from the clinic name and a seed number (the default run uses 400 patients per clinic and seed 42).
Dates are counted from a fixed anchor date, not from today, so the output does not depend on the machine or the day.
The acceptance test checks that the same arguments give equal output both in the same Python process and in a fresh
one, and that the next seed gives a different cohort.

## 5.1.2 Identifiers and keeping the clinics apart

- **Clinic prefixes.** Every row id starts with the clinic's prefix: `A-0001`, `A-ADM-00001` and so on for
  `Clinic_A`, and `B-…` for `Clinic_B`. Identifiers are therefore unique across the whole database, and one look at an
  id shows which clinic owns it.
- **Turkish identity numbers.** Each patient's `national_id` is an 11-digit number that passes the official Turkish
  identity number checksum: the 10th digit is computed from the first nine, and the 11th digit from the first ten.
  The two clinics use different first digits, so the same person can never appear in both cohorts.
- **Row-level security.** When the data is loaded, each clinic's rows are inserted with the database setting
  `app.current_tenant` set to that clinic. Every clinical table has forced row-level security, so even the table owner
  can only insert and read rows of the clinic named in that setting. Foreign keys include `tenant_id`, so a row can
  only point at rows of its own clinic.

## 5.1.3 Clinic protocols (tenant documents)

Each clinic has its own set of internal protocol documents (`A-PROT-01`, `A-PROT-02`, … and `B-PROT-01`, …), six per
clinic by default. `Clinic_A`'s protocols reflect a hospital setting (sepsis, inpatient hyperglycaemia, pneumonia,
discharge planning, anaemia work-up, contrast use), while `Clinic_B`'s reflect a research clinic (heart-failure
titration, kidney-disease follow-up, COPD action plans, research monitoring and consent). No protocol text appears in
both clinics. These documents are the clinic part of the corpus for the retrieval evaluation (Section 5.2). The protocol texts are synthetic, written for this project by the generator in `src/data/load_ehr_data.py`; the clinic names are labels only, and no data comes from either institution.

## 5.1.4 Shared literature: PubMedQA

As the shared corpus that both clinics may use, we load the expert-labelled subset `pqa_labeled` of PubMedQA (Jin et
al., 2019) from the Hugging Face dataset `qiaojin/PubMedQA`. This subset contains 1,000 question–answer instances
built from PubMed abstracts, according to the dataset card, and is released under the MIT licence. Each record becomes
one document with the scope `SHARED` and the id `PMQA-<pubid>`. The document's title is the research question, and its
text is the abstract's context paragraphs followed by the long answer.

## 5.1.5 Limitations

- **Synthetic distributions are not real ones.** Ages, diagnoses, lab values and readmissions follow rules we chose,
  not the statistics of a real hospital. The relationships between features are simpler and cleaner than in real
  records.
- **What this means for the readmission results.** The readmission model learns the patterns we built into the
  generator. Its results show that the pipeline works end to end, but they say little about how well it would predict
  readmission for real patients. Real clinical data, with missing values and noise, would very likely give lower scores.
- **Small, fixed vocabularies.** Names, diagnoses and drugs come from short lists, so the data is less varied than real
  records.
- **PubMedQA covers research abstracts, not clinic practice.** It is useful as shared background knowledge, but it does
  not replace local guidelines.

## References

Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., & Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question
Answering. In *Proceedings of EMNLP-IJCNLP 2019*. arXiv:1909.06146.

PubMedQA dataset card, Hugging Face: https://huggingface.co/datasets/qiaojin/PubMedQA
