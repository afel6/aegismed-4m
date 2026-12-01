"""HTTP client the Streamlit UI uses to call the AegisMed-4M gateway (docs/contracts/api.md).

Owner: M7. What each method must do, and the acceptance tests that check it, are in docs/tasks/M7.md.
"""

from collections.abc import Iterator

from src.core.schemas import (
    ClinicalQueryResponse,
    LabExtractionResult,
    Mode,
    PipelineStepEvent,
    SQLChartResponse,
    TenantID,
)


class ApiClient:
    """Calls the gateway for one clinic and one mode; every request carries X-Tenant-ID."""

    def __init__(self, base_url: str, tenant_id: TenantID, mode: Mode) -> None:
        raise NotImplementedError("M7: see docs/tasks/M7.md")

    def query(
        self, question: str, patient_id: str | None = None
    ) -> Iterator[PipelineStepEvent | ClinicalQueryResponse]:
        """POST /api/query: yields each step event as it streams in, then the final response."""
        raise NotImplementedError("M7: see docs/tasks/M7.md")

    def lab_report(self, image_bytes: bytes, filename: str, method: str) -> LabExtractionResult:
        """POST /api/lab-report: uploads one lab-report image, read with method VLM_NIM or OCR_LLM."""
        raise NotImplementedError("M7: see docs/tasks/M7.md")

    def sql(self, question: str) -> SQLChartResponse:
        """POST /api/sql: the SQL explorer's rows and chart for the question."""
        raise NotImplementedError("M7: see docs/tasks/M7.md")
