"""Synthetic EHR cohorts, clinic protocols and the shared PubMedQA corpus for AegisMed-4M.

Owner: M2. What each function must do, and the acceptance tests that check it, are in docs/tasks/M2.md.
Run as: python -m src.data.load_ehr_data --patients 400 --seed 42
"""

from src.core.schemas import Document, TenantID


def generate_cohort(tenant_id: TenantID, n_patients: int, seed: int) -> dict[str, list[dict]]:
    """One clinic's synthetic EHR: n_patients patients with admissions, lab panels and prescriptions.

    Keys are the tables of SCHEMA_COLUMNS; the same arguments give the same rows in every process.
    """
    raise NotImplementedError("M2: see docs/tasks/M2.md")


def generate_protocols(tenant_id: TenantID, n_docs: int = 6) -> list[Document]:
    """The clinic's own protocol documents, doc_id f"{prefix}-PROT-{i:02d}" from 01."""
    raise NotImplementedError("M2: see docs/tasks/M2.md")


def pubmedqa_to_documents(records: list[dict]) -> list[Document]:
    """One SHARED Document per PubMedQA record, doc_id f"PMQA-{pubid}"."""
    raise NotImplementedError("M2: see docs/tasks/M2.md")


def load_pubmedqa(n: int = 1000) -> list[dict]:
    """The first n records of Hugging Face qiaojin/PubMedQA (pqa_labeled), context as a list[str]."""
    raise NotImplementedError("M2: see docs/tasks/M2.md")


def seed_database(owner_url: str, cohorts: dict[TenantID, dict[str, list[dict]]]) -> dict[str, int]:
    """Inserts every clinic's cohort with app.current_tenant set to that clinic; returns rows per table."""
    raise NotImplementedError("M2: see docs/tasks/M2.md")


def main() -> None:
    """CLI: generate both clinics' cohorts and seed the database at POSTGRES_OWNER_URL."""
    raise NotImplementedError("M2: see docs/tasks/M2.md")


if __name__ == "__main__":
    main()
