"""Acceptance tests for M4: the lab-report parser (vision model and OCR paths) and the 10-image ground truth.

The task card is docs/tasks/M4.md. Every test is a strict xfail while tests/acceptance/pending/M4 exists.
"""

import io
import json
import math
import re
import struct
import zlib
from datetime import date

import pytest
from PIL import Image

from src.core.constants import BIOMARKER_UNITS, REF_RANGES, TENANT_PREFIX, TENANTS
from src.core.errors import CrossTenantAccessError, LLMUnavailableError, VisionParseError
from src.core.schemas import Biomarker, LabExtractionResult
from src.vision import vision_parser
from src.vision.vision_parser import MAX_IMAGE_BYTES, flag_for, parse_lab_report

pytestmark = pytest.mark.member("M4")

METHODS = ("VLM_NIM", "OCR_LLM")
# The upload limit of docs/contracts/api.md: 5 MiB.
UPLOAD_LIMIT_BYTES = 5_242_880
# Global constraint: no dataset over 5 MB in Git.
DATASET_MAX_BYTES = 5_000_000
N_REPORTS = 10
GROUND_TRUTH_KEYS = {"file", "tenant_id", "patient_ref", "report_date", "biomarkers"}
BIOMARKER_KEYS = {"name", "value", "unit"}
ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# Just outside a reference range: the first value that is no longer NORMAL in these tests.
BOUND_STEP = 0.01
# A PNG chunk is its 4-byte length, 4-byte type, data and 4-byte CRC; IEND, the last chunk, has no data.
CHUNK_OVERHEAD = 12
IEND_BYTES = CHUNK_OVERHEAD
FILLER_CHUNK = b"prVt"  # ancillary, private: every PNG reader skips it

# The biomarkers of tests/fixtures/lab_vlm_reply.json, flagged by REF_RANGES.
EXPECTED_BIOMARKERS = [
    Biomarker(name="Hemoglobin", value=13.4, unit="g/dL", flag="NORMAL"),
    Biomarker(name="WBC", value=12.6, unit="10^3/uL", flag="HIGH"),
    Biomarker(name="Glucose", value=64.0, unit="mg/dL", flag="LOW"),
    Biomarker(name="Creatinine", value=0.9, unit="mg/dL", flag="NORMAL"),
    Biomarker(name="HbA1c", value=6.1, unit="%", flag="HIGH"),
]
OCR_TEXT = (
    "İstinye University Hospital - Laboratory report\n"
    "Patient: A-0007    Date: 2026-11-28\n"
    "Hemoglobin 13.4 g/dL\nWBC 12.6 10^3/uL\nGlucose 64 mg/dL\nCreatinine 0.9 mg/dL\nHbA1c 6.1 %"
)
UNREADABLE_REPLY = "Sorry, the scan is too blurry to read."


def _image_bytes(image_format):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format=image_format)
    return buffer.getvalue()


PNG = _image_bytes("PNG")
JPEG = _image_bytes("JPEG")


def _png_of_size(size):
    """A valid PNG of exactly `size` bytes: PNG with one filler chunk before IEND."""
    data = bytes(size - len(PNG) - CHUNK_OVERHEAD)
    crc = zlib.crc32(FILLER_CHUNK + data)
    chunk = struct.pack(">I", len(data)) + FILLER_CHUNK + data + struct.pack(">I", crc)
    png = PNG[:-IEND_BYTES] + chunk + PNG[-IEND_BYTES:]
    assert len(png) == size
    return png


def _by_name(biomarkers):
    return sorted(biomarkers, key=lambda biomarker: biomarker.name)


def _assert_one_friendly_line(error):
    message = str(error)
    assert message.strip() and "\n" not in message, message


@pytest.fixture
def vlm_reply(pytestconfig):
    """The text of tests/fixtures/lab_vlm_reply.json: Clinic_A's patient A-0007, all five biomarkers."""
    return (pytestconfig.rootpath / "tests" / "fixtures" / "lab_vlm_reply.json").read_text(encoding="utf-8")


@pytest.fixture
def reply_fields(vlm_reply):
    return json.loads(vlm_reply)


@pytest.fixture(autouse=True)
def ocr_calls(monkeypatch):
    """Replaces ocr_image (RapidOCR) with a stand-in that records the bytes it gets and returns OCR_TEXT."""
    calls = []

    def fake_ocr(image_bytes):
        calls.append(image_bytes)
        return OCR_TEXT

    monkeypatch.setattr(vision_parser, "ocr_image", fake_ocr)
    return calls


def test_vlm_path_returns_validated_result(ctx_a, fake_llm, vlm_reply, reply_fields, ocr_calls):
    for image, mime in ((PNG, "image/png"), (JPEG, "image/jpeg")):
        llm = fake_llm([vlm_reply])

        result = parse_lab_report(ctx_a, image, "VLM_NIM", llm)

        assert isinstance(result, LabExtractionResult)
        assert result.method == "VLM_NIM"
        assert result.tenant_id == "Clinic_A"
        assert result.patient_ref == "A-0007"
        assert result.report_date == date(2026, 11, 28)
        assert _by_name(result.biomarkers) == _by_name(EXPECTED_BIOMARKERS)
        assert isinstance(result.latency_ms, float) and math.isfinite(result.latency_ms)
        assert result.latency_ms >= 0
        [call] = llm.calls
        assert "messages" not in call, "the vision path asks the vision model, not the chat model"
        assert call["ctx"] == ctx_a
        assert call["image_bytes"] == image
        assert call["mime"] == mime
        assert isinstance(call["prompt"], str) and call["prompt"].strip()
    assert ocr_calls == [], "the vision path never runs OCR"

    no_header = json.dumps({**reply_fields, "patient_ref": None, "report_date": None})
    result = parse_lab_report(ctx_a, PNG, "VLM_NIM", fake_llm([no_header]))
    assert result.patient_ref is None
    assert result.report_date is None


def test_tenant_comes_from_ctx_not_reply(ctx_a, ctx_b, fake_llm, reply_fields):
    for ctx, other in ((ctx_a, ctx_b), (ctx_b, ctx_a)):
        reply = json.dumps({**reply_fields, "tenant_id": other.tenant_id, "patient_ref": None})
        for method in METHODS:
            llm = fake_llm([reply])

            result = parse_lab_report(ctx, PNG, method, llm)

            assert result.tenant_id == ctx.tenant_id, method
            assert [call["ctx"] for call in llm.calls] == [ctx], method


def test_other_clinic_patient_never_moves_result_to_that_clinic(ctx_b, fake_llm, vlm_reply, reply_fields):
    """Clinic_B parses a report of Clinic_A's patient A-0007: refused, or the result stays Clinic_B's."""
    assert reply_fields["patient_ref"] == "A-0007"
    for method in METHODS:
        try:
            result = parse_lab_report(ctx_b, PNG, method, fake_llm([vlm_reply]))
        except CrossTenantAccessError:
            continue
        assert result.tenant_id == ctx_b.tenant_id == "Clinic_B", method


def test_flags_recomputed_and_bounds_inclusive(ctx_a, fake_llm, reply_fields):
    assert flag_for("Hemoglobin", 12.0) == "NORMAL"
    assert flag_for("Hemoglobin", 11.99) == "LOW"
    for name, (low, high) in REF_RANGES.items():
        assert flag_for(name, low) == "NORMAL", name
        assert flag_for(name, (low + high) / 2) == "NORMAL", name
        assert flag_for(name, high) == "NORMAL", name
        assert flag_for(name, low - BOUND_STEP) == "LOW", name
        assert flag_for(name, high + BOUND_STEP) == "HIGH", name

    # Each reply flag is wrong on purpose: the result carries flag_for's flag, never the reply's.
    cases = [
        ("Hemoglobin", 12.0, "LOW", "NORMAL"),
        ("WBC", 11.0, "HIGH", "NORMAL"),
        ("Glucose", 69.99, "NORMAL", "LOW"),
        ("Creatinine", 1.31, "NORMAL", "HIGH"),
        ("HbA1c", 4.0, "LOW", "NORMAL"),
    ]
    biomarkers = [
        {"name": name, "value": value, "unit": BIOMARKER_UNITS[name], "flag": wrong}
        for name, value, wrong, _ in cases
    ]
    expected = [
        Biomarker(name=name, value=value, unit=BIOMARKER_UNITS[name], flag=right)
        for name, value, _, right in cases
    ]
    reply = json.dumps({**reply_fields, "biomarkers": biomarkers})
    for method in METHODS:
        result = parse_lab_report(ctx_a, PNG, method, fake_llm([reply]))

        assert _by_name(result.biomarkers) == _by_name(expected), method


def test_unknown_biomarker_dropped(ctx_a, fake_llm, reply_fields):
    known = [
        {"name": "Hemoglobin", "value": 13.4, "unit": "g/dL"},
        {"name": "Glucose", "value": 101, "unit": "mg/dL"},
    ]
    # Names are exact, so "hemoglobin" is unknown. An unknown entry is dropped whatever it holds.
    unknown = [
        {"name": "Platelets", "value": 250, "unit": "10^3/uL"},
        {"name": "hemoglobin", "value": 9.1, "unit": "g/dL"},
        {"name": "Sodium", "value": "see note", "unit": "mmol/L"},
    ]
    mixed = json.dumps({**reply_fields, "biomarkers": [known[0], *unknown, known[1]]})
    only_unknown = json.dumps({**reply_fields, "biomarkers": unknown})
    expected = [
        Biomarker(name="Hemoglobin", value=13.4, unit="g/dL", flag="NORMAL"),
        Biomarker(name="Glucose", value=101.0, unit="mg/dL", flag="HIGH"),
    ]
    for method in METHODS:
        result = parse_lab_report(ctx_a, PNG, method, fake_llm([mixed]))
        assert _by_name(result.biomarkers) == _by_name(expected), method

        result = parse_lab_report(ctx_a, PNG, method, fake_llm([only_unknown]))
        assert result.biomarkers == [], method


def test_invalid_json_raises_vision_parse_error(ctx_a, fake_llm, reply_fields):
    header = {"patient_ref": "A-0007", "report_date": "2026-11-28"}
    invalid_replies = [
        "",
        UNREADABLE_REPLY,
        '{"patient_ref": "A-0007", "biomarkers": [',
        "null",
        "[]",
        json.dumps(header),
        json.dumps({**header, "biomarkers": None}),
        json.dumps({**header, "biomarkers": "Hemoglobin 13.4 g/dL"}),
        json.dumps({**header, "biomarkers": ["Hemoglobin 13.4 g/dL"]}),
        json.dumps({**header, "biomarkers": [{"name": "Glucose", "value": "low", "unit": "mg/dL"}]}),
        json.dumps({**header, "biomarkers": [{"name": "Glucose", "unit": "mg/dL"}]}),
        json.dumps({**reply_fields, "report_date": "31/12/2026"}),
        # json.dumps writes these values as NaN and Infinity: not JSON, though Python's json.loads reads them.
        json.dumps({**header, "biomarkers": [{"name": "Glucose", "value": math.nan, "unit": "mg/dL"}]}),
        json.dumps({**header, "biomarkers": [{"name": "WBC", "value": math.inf, "unit": "10^3/uL"}]}),
    ]
    for method in METHODS:
        for reply in invalid_replies:
            # One reply only: the parser asks the model once and never retries.
            with pytest.raises(VisionParseError) as caught:
                parse_lab_report(ctx_a, PNG, method, fake_llm([reply]))
            _assert_one_friendly_line(caught.value)
        with pytest.raises(VisionParseError) as caught:
            parse_lab_report(ctx_a, PNG, method, fake_llm([UNREADABLE_REPLY]))
        assert UNREADABLE_REPLY not in str(caught.value), "the error message never quotes the model's reply"

        # A model that gives no reply is a different failure (HTTP 503), not an unreadable report.
        with pytest.raises(LLMUnavailableError):
            parse_lab_report(ctx_a, PNG, method, fake_llm([]))


def test_non_image_bytes_rejected(ctx_a, fake_llm, vlm_reply, ocr_calls):
    # Only PNG and JPEG are accepted, judged by the file signature; GIF and BMP are images of other formats.
    not_accepted = {
        "pdf": b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n",
        "empty": b"",
        "text": b"Hemoglobin 13.4 g/dL",
        "gif": _image_bytes("GIF"),
        "bmp": _image_bytes("BMP"),
    }
    for method in METHODS:
        for kind, data in not_accepted.items():
            llm = fake_llm([vlm_reply])

            with pytest.raises(VisionParseError) as caught:
                parse_lab_report(ctx_a, data, method, llm)

            _assert_one_friendly_line(caught.value)
            assert llm.calls == [], (method, kind)
    assert ocr_calls == []


def test_oversize_rejected(ctx_a, fake_llm, vlm_reply, ocr_calls):
    assert MAX_IMAGE_BYTES == UPLOAD_LIMIT_BYTES
    largest = _png_of_size(UPLOAD_LIMIT_BYTES)
    too_large = _png_of_size(UPLOAD_LIMIT_BYTES + 1)

    for method in METHODS:
        llm = fake_llm([vlm_reply])
        with pytest.raises(VisionParseError) as caught:
            parse_lab_report(ctx_a, too_large, method, llm)
        _assert_one_friendly_line(caught.value)
        assert llm.calls == [], method
    assert ocr_calls == []

    vlm = fake_llm([vlm_reply])
    assert parse_lab_report(ctx_a, largest, "VLM_NIM", vlm).method == "VLM_NIM"
    assert vlm.calls[0]["image_bytes"] == largest
    assert parse_lab_report(ctx_a, largest, "OCR_LLM", fake_llm([vlm_reply])).method == "OCR_LLM"
    assert ocr_calls == [largest]


def test_ocr_path_feeds_ocr_text_to_llm(ctx_a, fake_llm, vlm_reply, ocr_calls):
    llm = fake_llm([vlm_reply])

    result = parse_lab_report(ctx_a, PNG, "OCR_LLM", llm)

    assert ocr_calls == [PNG]
    [call] = llm.calls
    assert "messages" in call, "the OCR path asks the chat model, not the vision model"
    assert call["ctx"] == ctx_a
    assert call["json_mode"] is True
    contents = [message["content"] for message in call["messages"]]
    assert any(OCR_TEXT in content for content in contents), "the OCR text reaches the model verbatim"
    assert isinstance(result, LabExtractionResult)
    assert result.method == "OCR_LLM"
    assert result.tenant_id == "Clinic_A"
    assert result.patient_ref == "A-0007"
    assert result.report_date == date(2026, 11, 28)
    assert _by_name(result.biomarkers) == _by_name(EXPECTED_BIOMARKERS)


def _assert_ground_truth_entry(entry, folder):
    assert isinstance(entry, dict) and set(entry) == GROUND_TRUTH_KEYS, entry
    name = entry["file"]
    assert isinstance(name, str) and name.endswith(".png") and "/" not in name and "\\" not in name, entry
    with Image.open(folder / name) as image:
        assert image.format == "PNG", name
        image.verify()
    tenant = entry["tenant_id"]
    assert tenant in TENANTS, entry
    patient = entry["patient_ref"]
    assert isinstance(patient, str) and re.fullmatch(rf"{TENANT_PREFIX[tenant]}-[0-9]{{4,}}", patient), entry
    assert isinstance(entry["report_date"], str) and ISO_DATE.fullmatch(entry["report_date"]), entry
    date.fromisoformat(entry["report_date"])
    biomarkers = entry["biomarkers"]
    assert isinstance(biomarkers, list) and biomarkers, entry
    for biomarker in biomarkers:
        assert isinstance(biomarker, dict) and set(biomarker) == BIOMARKER_KEYS, (name, biomarker)
        assert biomarker["name"] in BIOMARKER_UNITS, (name, biomarker)
        assert biomarker["unit"] == BIOMARKER_UNITS[biomarker["name"]], (name, biomarker)
        value = biomarker["value"]
        assert isinstance(value, int | float) and not isinstance(value, bool), (name, biomarker)
        assert math.isfinite(value), (name, biomarker)
    names = [biomarker["name"] for biomarker in biomarkers]
    assert len(set(names)) == len(names), f"{name}: a biomarker appears twice"


def test_ground_truth_set_has_10_images(pytestconfig):
    folder = pytestconfig.rootpath / "eval" / "data" / "lab_reports"

    entries = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))

    assert isinstance(entries, list) and len(entries) == N_REPORTS
    for entry in entries:
        _assert_ground_truth_entry(entry, folder)
    files = [entry["file"] for entry in entries]
    assert len(set(files)) == N_REPORTS, "each image has one entry"
    assert {path.name for path in folder.iterdir() if path.suffix.lower() == ".png"} == set(files)
    assert sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()) <= DATASET_MAX_BYTES
