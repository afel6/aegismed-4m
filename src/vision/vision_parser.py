"""Lab-report parser for AegisMed-4M: one PNG or JPEG lab report in, validated biomarker values out.

Owner: M4. What each function must do, and the acceptance tests that check it, are in docs/tasks/M4.md.
"""

from typing import Literal

from src.core.ports import LLMClient
from src.core.schemas import BiomarkerName, LabExtractionResult, TenantContext

# Largest image accepted, in bytes: the upload limit of docs/contracts/api.md.
MAX_IMAGE_BYTES = 5 * 1024 * 1024


def parse_lab_report(
    ctx: TenantContext, image_bytes: bytes, method: Literal["VLM_NIM", "OCR_LLM"], llm: LLMClient
) -> LabExtractionResult:
    """Reads the report with the vision model (VLM_NIM) or with OCR and the chat model (OCR_LLM)."""
    raise NotImplementedError("M4: see docs/tasks/M4.md")


def ocr_image(image_bytes: bytes) -> str:
    """The text RapidOCR reads in the image."""
    raise NotImplementedError("M4: see docs/tasks/M4.md")


def flag_for(name: BiomarkerName, value: float) -> Literal["LOW", "NORMAL", "HIGH"]:
    """LOW below the REF_RANGES range of name, HIGH above it, NORMAL inside it, both bounds included."""
    raise NotImplementedError("M4: see docs/tasks/M4.md")
