"""Frozen data contracts shared by every module, the HTTP API and the tests.

Every model is immutable and refuses unknown fields. Field order is the JSON key order.
"""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TenantID = Literal["Clinic_A", "Clinic_B"]
Scope = Literal["Clinic_A", "Clinic_B", "SHARED"]
Mode = Literal["CLOUD_NIM", "AIRGAPPED_LOCAL"]
StepName = Literal[
    "TENANT_VERIFIED", "VISION_OCR", "RDL_RISK", "ATLASKV", "RAG", "SAFE_SQL", "PII_GUARDRAIL", "ANSWER"
]
BiomarkerName = Literal["Hemoglobin", "WBC", "Glucose", "Creatinine", "HbA1c"]


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TenantContext(_Contract):
    tenant_id: TenantID
    trace_id: str
    mode: Mode = "AIRGAPPED_LOCAL"


class PipelineStepEvent(_Contract):
    trace_id: str
    tenant_id: TenantID
    step: StepName
    status: Literal["started", "done", "blocked", "error"]
    latency_ms: float = 0.0
    mode: Mode
    detail: str = ""


class Document(_Contract):
    doc_id: str
    tenant_id: Scope
    title: str
    text: str
    source: str


class Passage(_Contract):
    doc_id: str
    tenant_id: Scope
    text: str
    score: float
    source: str


class RetrievalResult(_Contract):
    query: str
    tenant_id: TenantID
    passages: list[Passage]


class Biomarker(_Contract):
    name: BiomarkerName
    value: float
    unit: str
    flag: Literal["LOW", "NORMAL", "HIGH"]


class LabExtractionResult(_Contract):
    tenant_id: TenantID
    patient_ref: str | None = None
    report_date: date | None = None
    biomarkers: list[Biomarker]
    method: Literal["VLM_NIM", "OCR_LLM"]
    latency_ms: float


class Triple(_Contract):
    subject: str
    predicate: str
    object: str
    tenant_scope: Scope
    source: str


class RDLPrognosis(_Contract):
    tenant_id: TenantID
    patient_id: str
    readmission_risk: float = Field(ge=0, le=1)
    label: Literal["High", "Low"]
    model: str


class SQLResult(_Contract):
    sql_executed: str
    rows: list[dict[str, Any]]


class ChartDataset(_Contract):
    label: str
    data: list[float]


class SQLChartResponse(_Contract):
    tenant_id: TenantID
    question: str
    sql_executed: str
    chart_type: Literal["bar", "line", "pie", "table"]
    labels: list[str]
    datasets: list[ChartDataset]
    rows: list[dict[str, Any]]


class ClinicalQueryResponse(_Contract):
    trace_id: str
    tenant_id: TenantID
    answer: str
    citations: list[Passage] = []
    prognosis: RDLPrognosis | None = None
    triples_used: list[Triple] = []
    sql: SQLChartResponse | None = None
    events: list[PipelineStepEvent] = []
