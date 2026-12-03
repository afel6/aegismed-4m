"""Lab-report parser for AegisMed-4M: one PNG or JPEG lab report in, validated biomarker values out.

Owner: M4. What each function must do, and the acceptance tests that check it, are in docs/tasks/M4.md.
"""

import functools
import io
import json
import math
import re
import time
from datetime import date, datetime
from typing import Any, Literal

from PIL import Image

from src.core.constants import BIOMARKER_UNITS, REF_RANGES, TENANT_PREFIX
from src.core.errors import CrossTenantAccessError, VisionParseError
from src.core.ports import LLMClient
from src.core.schemas import Biomarker, BiomarkerName, LabExtractionResult, TenantContext

# Largest image accepted, in bytes: the upload limit of docs/contracts/api.md.
MAX_IMAGE_BYTES = 5 * 1024 * 1024

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"
# The whitespace JSON allows between tokens (RFC 8259); str.strip() would also strip other Unicode spaces.
JSON_WHITESPACE = " \t\n\r"

_UNITS_TEXT = ", ".join(f"{name} ({unit})" for name, unit in BIOMARKER_UNITS.items())

PROMPT = (
    "You read one scanned laboratory report. Extract the patient id, the report date and these five "
    f"biomarkers if they appear: {_UNITS_TEXT}.\n"
    "Answer with one JSON object only, no code fence and no other text, in exactly this shape:\n"
    '{"patient_ref": "A-0007", "report_date": "YYYY-MM-DD", '
    '"biomarkers": [{"name": "Hemoglobin", "value": 13.4, "unit": "g/dL"}]}\n'
    "Rules: use the biomarker names exactly as written above; value is a number as printed on the report; "
    "leave out a biomarker that is not on the report; use null for a patient id or date you cannot read; "
    "do not add flags or interpretations."
)

_FENCE = re.compile(r"^```(?:json)?[ \t\n\r]*(.*?)[ \t\n\r]*```$", re.DOTALL)


def parse_lab_report(
    ctx: TenantContext, image_bytes: bytes, method: Literal["VLM_NIM", "OCR_LLM"], llm: LLMClient
) -> LabExtractionResult:
    """Reads the report with the vision model (VLM_NIM) or with OCR and the chat model (OCR_LLM)."""
    started = time.perf_counter()
    mime = _check_image(image_bytes)

    if method == "VLM_NIM":
        reply = llm.chat_vision(ctx, PROMPT, image_bytes, mime)
    else:
        text = ocr_image(image_bytes)
        messages = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": f"Text read from the lab report by OCR:\n{text}"},
        ]
        reply = llm.chat(ctx, messages, json_mode=True)

    fields = _read_reply(reply)
    patient_ref = _read_patient_ref(fields.get("patient_ref"))
    if patient_ref is not None and _tenant_of(patient_ref) not in (None, ctx.tenant_id):
        raise CrossTenantAccessError("This lab report belongs to a patient of another clinic.")

    return LabExtractionResult(
        tenant_id=ctx.tenant_id,
        patient_ref=patient_ref,
        report_date=_read_date(fields.get("report_date")),
        biomarkers=_read_biomarkers(fields.get("biomarkers")),
        method=method,
        latency_ms=float((time.perf_counter() - started) * 1000),
    )


@functools.cache
def _ocr_engine() -> Any:
    """Builds the RapidOCR engine once, on first use, so importing this module stays fast."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_image(image_bytes: bytes) -> str:
    """The text RapidOCR reads in the image."""
    result, _elapsed = _ocr_engine()(image_bytes)
    if not result:
        return ""
    return "\n".join(str(line[1]) for line in result)


def flag_for(name: BiomarkerName, value: float) -> Literal["LOW", "NORMAL", "HIGH"]:
    """LOW below the REF_RANGES range of name, HIGH above it, NORMAL inside it, both bounds included."""
    low, high = REF_RANGES[name]
    if value < low:
        return "LOW"
    if value > high:
        return "HIGH"
    return "NORMAL"


def _check_image(image_bytes: bytes) -> str:
    """The image's MIME type; raises VisionParseError for an oversize or non-PNG/JPEG file."""
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise VisionParseError("The image is larger than the 5 MB upload limit.")
    if image_bytes.startswith(PNG_SIGNATURE):
        mime, image_format = "image/png", "PNG"
    elif image_bytes.startswith(JPEG_SIGNATURE):
        mime, image_format = "image/jpeg", "JPEG"
    else:
        raise VisionParseError("Only PNG and JPEG lab-report images are accepted.")
    _decode(image_bytes, image_format)
    return mime


def _decode(image_bytes: bytes, image_format: str) -> None:
    """Decodes the whole image; raises VisionParseError for a damaged, mislabelled or bomb file."""
    try:
        with Image.open(io.BytesIO(image_bytes), formats=[image_format]) as image:
            image.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise VisionParseError("The lab-report image is damaged or could not be decoded.") from None


def _refuse_constant(_name: str) -> float:
    raise ValueError("NaN and Infinity are not JSON")


def _read_reply(reply: str) -> dict[str, Any]:
    """The reply as a JSON object; raises VisionParseError, never quoting the reply."""
    text = (reply or "").strip(JSON_WHITESPACE)
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    try:
        fields = json.loads(text, parse_constant=_refuse_constant)
    except (ValueError, RecursionError):
        raise VisionParseError("The lab report could not be read: the reply is not valid JSON.") from None
    if not isinstance(fields, dict):
        raise VisionParseError("The lab report could not be read: the model reply was not a JSON object.")
    return fields


def _read_patient_ref(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise VisionParseError("The lab report could not be read: the patient id is not text.")
    return value.strip(JSON_WHITESPACE) or None


def _tenant_of(patient_ref: str) -> str | None:
    """The tenant whose TENANT_PREFIX starts this patient id, or None for an id of no known form."""
    for tenant, prefix in TENANT_PREFIX.items():
        if re.fullmatch(rf"{prefix}-[0-9]{{4,}}", patient_ref):
            return tenant
    return None


def _read_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(value).date()
        except ValueError:
            pass
    raise VisionParseError("The lab report could not be read: the report date is not a valid date.")


def _read_value(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise VisionParseError("The lab report could not be read: a biomarker value is missing.")
    if isinstance(value, int | float):
        try:
            number = float(value)
        except OverflowError:
            raise VisionParseError("The lab report could not be read: a value is too large.") from None
    elif isinstance(value, str):
        try:
            number = float(value.strip(JSON_WHITESPACE))
        except (ValueError, OverflowError):
            raise VisionParseError(
                "The lab report could not be read: a biomarker value is not a number."
            ) from None
    else:
        raise VisionParseError("The lab report could not be read: a biomarker value is not a number.")
    if not math.isfinite(number):
        raise VisionParseError("The lab report could not be read: a biomarker value is not a finite number.")
    return number


def _read_biomarkers(items: Any) -> list[Biomarker]:
    """The contract biomarkers of the reply, each flagged by flag_for; unknown names are dropped."""
    if not isinstance(items, list):
        raise VisionParseError("The lab report could not be read: the biomarker list is missing.")
    biomarkers = []
    for item in items:
        if not isinstance(item, dict):
            raise VisionParseError("The lab report could not be read: a biomarker entry is not an object.")
        name = item.get("name")
        if not isinstance(name, str) or name not in BIOMARKER_UNITS:
            continue
        value = _read_value(item.get("value"))
        unit = item.get("unit")
        if not isinstance(unit, str) or not unit.strip(JSON_WHITESPACE):
            unit = BIOMARKER_UNITS[name]
        biomarkers.append(Biomarker(name=name, value=value, unit=unit, flag=flag_for(name, value)))
    return biomarkers
