import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest
from model_server import HANG_S
from redaction import PHONE, VALID_ID, redact

REPO = Path(__file__).resolve().parents[2]
MAX_RUN_S = 1.0  # processor time for a run of 100,000 characters


# --- what is a phone number ---


@pytest.mark.parametrize(
    "phone",
    [
        PHONE,
        "+905321234567",
        "+90 (532) 123 45 67",
        "0090 532 123 45 67",
        "90 532 123 45 67",
        "05321234567",
        "0532 123 45 67",
        "0532-123-45-67",
        "0532.123.45.67",
        "0532,123,45,67",
        "0 532 123 45 67",
        "0(532) 123 45 67",
        "0212 555 12 34",
        "0850 222 0 123",
        "+90 444 0 123",
        "5321234567",
        "532 123 45 67",
        "212 555 12 34",
        "2125551234",
        "(212) 555 12 34",
        "+1 415 555 2671",
        "+44 20 7946 0958",
        "+4930123456",
        "+4930 1234567-0",
        "+33 6 12 34 56 78",
        "+ 33 6 12 34 56 78",
        "+33 (0)6 12 34 56 78",
        "+49 (0)30 123456",
        "+44 (0)20 7946 0958",
        "+31 6 12345678",
        "+32 2 123 45 67",
        "+46 8 123 456 78",
        "+61 4 1234 5678",
        "+966 5 1234 5678",
        "+971 4 123 4567",
        "+43 1 12345678",
        "+43 1 123 45 67 8",
        "+81 3 1234 5678",
        "0033 6 12 34 56 78",
        "00 33 6 12 34 56 78",
        "00(33) 6 12 34 56 78",
        "00 (33) 6 12 34 56 78",
        "(00 33) 6 12 34 56 78",
        "+(33) 6 12 34 56 78",
        "0.212.555.12.34",
        "0.212 555 12 34",
        "0. 212 555 12 34",
        "0.212.555 12 34",
        "0.212-555-12-34",
        "0.212.5551234",
        "0.212.555.1234",
        "0.850 222 0 123",
        "(0.212) 555 12 34",
        "0/212 555 12 34",
        "0/212/555 12 34",
        "(0/212) 555 12 34",
        "0 - 212 555 12 34",
        "0 \u2013 212 555 12 34",
        "0\u2013212 555 12 34",
        "0\u2011212\u2011555\u201112\u201134",
        "0\u202f212 555 12 34",
        "+90\u00a0532\u202f123\u00a045\u00a067",
        "0532\u2010123\u201145\u201367",
        "0532\n123 45\r\n67",
    ],
)
def test_phone_number_is_replaced(phone):
    assert redact(f"Call {phone} today") == "Call [PHONE] today"


@pytest.mark.parametrize(
    "text, replaced",
    [
        ("123 456 7890", "[PHONE]"),  # ten digits
        ("123 456 789", "123 456 789"),
        ("+677 12345", "[PHONE]"),  # eight digits from the plus
        ("+677 1234", "+677 1234"),
        ("00 12 34 56", "[PHONE]"),  # eight digits, a 00 first
        ("Tel: 00 12 34 56", "Tel: [PHONE]"),
        ("-(00 12 34 56)", "-[PHONE])"),
        ("00 12 34 5", "00 12 34 5"),
        ("(+677) 12345", "[PHONE]"),  # after a separator
        ("5 +677 12345", "[PHONE]"),
        ("2. +677 12345", "[PHONE]"),
        ("5 +677 1234", "5 +677 1234"),  # eight digits, seven of them from the plus
        ("5 00 12 34 56", "5 00 12 34 56"),  # a 00 inside a run is no prefix
        ("10.000.000", "10.000.000"),
        ("Protein 2+ 120/80 98.6", "Protein 2+ 120/80 98.6"),  # a plus after a digit is no prefix
    ],
)
def test_ten_digits_or_eight_after_a_prefix_are_a_phone_number(text, replaced):
    assert redact(text) == replaced


def test_every_space_and_dash_is_a_separator():
    spaces = [char for char in map(chr, range(sys.maxunicode + 1)) if char.isspace()]
    dashes = [char for char in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(char) == "Pd"]
    without_width = ["\u200b", "\u2060", "\ufeff"]
    other_dashes = ["\u00ad", "\u2043", "\u2053", "\u2212"]

    for char in [*spaces, *without_width, *dashes, *other_dashes]:
        assert redact(f"Tel: 0{char}212{char}555 12 34.") == "Tel: [PHONE].", ascii(char)


# --- the whole run goes, and only the run ---


@pytest.mark.parametrize(
    "numbers",
    [
        "00 90 212 555 12 34 / 0532 123 45 67",
        "00 49 30 1234 5678 / 0212 555 12 34",
        "00 49 30 12345678 / 0532 123 45 67",
        "00 1 415 555 2671 / 0532 123 45 67",
        "+44 20 7946 0958 / 0532 123 45 67",
        "+49 30 12345678 / 0532 123 45 67",
        "0532 123 45 67 - 0212 555 12 34",
        "0532 123 45 67,0212 555 12 34",
        "0532 123 45 67\n0212 555 12 34",
        "0.850 120 0532 123 45 67",
        "00 12345678 0532 123 45 67",
    ],
)
def test_several_numbers_in_one_run_leave_no_digit(numbers):
    assert redact(f"Tel: {numbers}.") == "Tel: [PHONE]."


@pytest.mark.parametrize(
    "text, replaced",
    [
        ("Tel:0033 6 12 34 56 78", "Tel:[PHONE]"),
        ("Tel:00 33 6 12 34 56 78", "Tel:[PHONE]"),
        ("Tel2:00 33 6 12 34 56 78", "Tel2:[PHONE]"),
        ("7,0033 6 12 34 56 78", "[PHONE]"),
        ("5,00 33 6 12 34 56 78", "[PHONE]"),
        (f"{PHONE}, 12 yaşında", "[PHONE], 12 yaşında"),  # a comma before a space ends the run
        (f"{PHONE} 12 yaşında", "[PHONE] yaşında"),
        ("0.212 555 12 34, 12 yaşında", "[PHONE], 12 yaşında"),
        ("00 33 6 12 34 56 78 (ev) 12", "[PHONE] (ev) 12"),
        ("0532 123 45 67\n\nHbA1c 7.2", "[PHONE]\n\nHbA1c 7.2"),
        ("0532 123 45 67'yi ara", "[PHONE]'yi ara"),
        ("Ara: - 0532 123 45 67 - .", "Ara: - [PHONE] - ."),
    ],
)
def test_text_around_a_run_stays(text, replaced):
    assert redact(text) == replaced


@pytest.mark.parametrize(
    "text, replaced",
    [
        (f"{VALID_ID} {PHONE}", "[ID] [PHONE]"),
        (f"{PHONE} {VALID_ID}", "[PHONE] [ID]"),
        (f"{VALID_ID} / (({VALID_ID}))", "[ID] / (([ID]))"),
        (f"5 {VALID_ID} 120/80", "[PHONE] [ID] [PHONE]"),  # the rest of a run with ten digits or more
        (f"+49 {VALID_ID}", "[PHONE] [ID]"),
        (f"{VALID_ID}, 5 mg, {PHONE}", "[ID], 5 mg, [PHONE]"),
    ],
)
def test_a_turkish_id_in_a_run_keeps_its_label(text, replaced):
    assert redact(text) == replaced


# --- patient ids and dates ---


@pytest.mark.parametrize(
    "text",
    [
        "A-0001 2026-11-20",
        "20.11.2026 14:30",
        "20/11/2026 14:30",
        "20-11-2026 14:30",
        "2026-11-20 14:30",
        "2026-11-20 14:30:00",
        "2026-11-20T14:30:00 120/80",
        "20.11.2026 - 01.12.2026",
        "20.11.2026-01.12.2026",
        "2026-11-20/2026-12-01",
        "29.02.2024 14:30",
        "Blood group A+ 2026-11-20",
        "HBsAg (+) 2026-11-20",
        "Protein + 20.11.2026",
        "A-1234 120/80",  # nine digits, no 00 first: no phone number
        "5 20.11.2026",
        "0532 A-0001",
    ],
)
def test_a_patient_id_or_a_date_stays(text):
    assert redact(text) == text


@pytest.mark.parametrize(
    "text, replaced",
    [
        ("A-0532 123 45 67", "A-0532 [PHONE]"),
        ("A-0001 120/80", "A-0001 [PHONE]"),
        ("B-0042 120/80", "B-0042 [PHONE]"),
        ("A-123456 120/80", "A-123456 [PHONE]"),
        ("patient A-0001 2026", "patient A-0001 [PHONE]"),
        ("A-0001, B-0002; A-0003/A-0004 120/80", "A-0001, B-0002; A-0003/A-0004 [PHONE]"),
        ("(A-0001) 120/80 72", "(A-0001) [PHONE]"),
        ("_A-0001 120/80_", "_A-0001 [PHONE]_"),
        ("A-0001 +677 12345", "A-0001 [PHONE]"),
        ("A-0001 20.11.2026 5", "A-0001 20.11.2026 [PHONE]"),
        (f"A-0001 {VALID_ID} 20.11.2026", "A-0001 [ID] 20.11.2026"),
        (f"{PHONE}-A-0001-{PHONE}", "[PHONE]-A-0001-[PHONE]"),
        ("0532 12.01.2026", "[PHONE] 12.01.2026"),
        ("0 532 12.01.2026", "[PHONE] 12.01.2026"),
        ("0532 123 12.01.2026", "[PHONE] 12.01.2026"),
        ("(0532) 12.01.2026", "[PHONE]) 12.01.2026"),
        ("(532) 123 12.01.2026", "[PHONE] 12.01.2026"),
        ("0532,12.01.2026", "[PHONE],12.01.2026"),
        ("+90 532 12.01.2026", "[PHONE] 12.01.2026"),
        ("+1 415 12.01.2026", "[PHONE] 12.01.2026"),
        ("+45 20-11-2026", "[PHONE] 20-11-2026"),
        ("0532 123 45 67,20.11.2026,0212 555 12 34", "[PHONE],20.11.2026,[PHONE]"),
        (f"{PHONE} 20.11.2026", "[PHONE] 20.11.2026"),
        (f"20.11.2026 {PHONE}", "20.11.2026 [PHONE]"),
        (f"20.11.2026 14:30 {PHONE}", "20.11.2026 14:30 [PHONE]"),
        ("20.11.2026 14:30 0532 123 45 67", "20.11.2026 14:30 [PHONE]"),
        ("2026-11-20 14:30:59 0532 123 45 67", "2026-11-20 14:30:59 [PHONE]"),
        ("2026-11-20T14:30:59 0532 123 45 67", "2026-11-20T14:30:59 [PHONE]"),
        ("20.11.2026 \n14:30 1234567890", "20.11.2026 \n14:30 [PHONE]"),
        ("20.11.2026 23:59 1234567890", "20.11.2026 23:59 [PHONE]"),
        ("20.11.2026 14:30:00 120/80 5", "20.11.2026 14:30:00 [PHONE]"),
        ("20.11.2026 24:00 1234567890", "20.11.2026 [PHONE]:[PHONE]"),  # no time
        ("20.11.2026 14:60 1234567890", "20.11.2026 [PHONE]:[PHONE]"),
        ("14:30 20.11.2026", "14:[PHONE] 20.11.2026"),  # a time before the date
        ("08:00 20.11.2026 120/80", "08:[PHONE] 20.11.2026 [PHONE]"),
        ("01.01.1900 14", "01.01.1900 [PHONE]"),
        ("31.12.2099 14", "31.12.2099 [PHONE]"),
        ("2026-11-20 120/80", "2026-11-20 [PHONE]"),
        ("Na+ 140 20.11.2026", "Na[PHONE] 20.11.2026"),
        ("Glucose 210 20.11.2026", "Glucose [PHONE] 20.11.2026"),
        ("Creatinine 0.95 20.11.2026", "Creatinine [PHONE] 20.11.2026"),
        ("Grade +2 20.11.2026", "Grade [PHONE] 20.11.2026"),
        ("010 20.11.2026", "[PHONE] 20.11.2026"),
        ("WBC 10500 20.11.2026", "WBC [PHONE] 20.11.2026"),
    ],
)
def test_all_else_in_a_phone_number_is_replaced_whatever_its_length(text, replaced):
    assert redact(text) == replaced


@pytest.mark.parametrize(
    "text, replaced",
    [
        ("0212-555-12-34", "[PHONE]"),
        ("+47 12-03-4567", "[PHONE]"),  # no year of 1900 to 2099
        ("31.12.1899 14", "[PHONE]"),
        ("01.01.2100 14", "[PHONE]"),
        ("0212-11-22 345", "[PHONE]"),
        ("30-12-0212 34", "[PHONE]"),
        ("+49-30-12-3456", "[PHONE]"),
        ("+49-30-12-2045", "[PHONE]"),  # the separator of the date joins more digits to it
        ("20-11-2026-25-11-2026", "[PHONE]"),
        ("30-12-2045-78", "[PHONE]"),
        ("30-12-3456-78", "[PHONE]"),
        ("30/12/2045/78", "[PHONE]"),
        ("30/12/3456/78", "[PHONE]"),
        ("30.12.2045.78", "[PHONE]"),
        ("30.12.3456.78", "[PHONE]"),
        ("12-2026-11-20", "[PHONE]"),
        ("2026-11-20-12", "[PHONE]"),
        ("20.11/2026 14", "[PHONE]"),
        ("2026/11/20 14", "[PHONE]"),
        ("120.11.2026 14", "[PHONE]"),
        ("20.11.20261 14", "[PHONE]"),
        ("12026-11-20 14", "[PHONE]"),
        ("2026-11-201 14", "[PHONE]"),
        ("00.11.2026 14", "[PHONE]"),
        ("32.11.2026 14", "[PHONE]"),
        ("31.11.2026 14", "[PHONE]"),
        ("29.02.2026 14", "[PHONE]"),
        ("20.00.2026 14", "[PHONE]"),
        ("2026-13-20 14", "[PHONE]"),
        ("A-001 1234567", "A-[PHONE]"),
        ("A-1234567 890", "A-[PHONE]"),
        ("C-0001 120/80", "C-[PHONE]"),
        ("a-0001 120/80", "a-[PHONE]"),
        ("A‑0001 120/80", "A‑[PHONE]"),
        ("A-٠٠٠١ 120/80 7", "A-[PHONE]"),
        ("SUB-0001 120/80", "SUB-[PHONE]"),
        ("ÇB-0001 120/80", "ÇB-[PHONE]"),
        ("5A-0001 120/80", "5A-[PHONE]"),
        ("²A-0001 120/80", "²A-[PHONE]"),
    ],
)
def test_other_shapes_are_part_of_a_phone_number(text, replaced):
    assert redact(text) == replaced


# --- clinical text ---


@pytest.mark.parametrize(
    "text",
    [
        "Why is patient A-0001 at risk of readmission?",
        "A-12345 and A-0002",
        "B-PROT-01",
        "Admitted 2026-11-20, discharged 2026-12-01.",
        "20.11.2026",
        "20/11/2026",
        "14:30",
        "08:00-09:30",
        "BP 120/80, HbA1c 7.2 %, WBC 4.0-11.0 10^3/uL",
        "Glucose 210 180 95",
        "1.00 0.95 1.10",
        "2.00 1.50 0.75",
        "0.250 0.300 8",
        "+2 10 20 30",
        "0.6, 0.9, 1.2, 1.3, 1.1, 1.0",
        "ICD E11.9, 1000000 units, 1-800 mg",
        "Metformin 2x1000 mg, 10.000.000 IU",
    ],
)
def test_clinical_text_stays_as_it_is(text):
    assert redact(text) == text


@pytest.mark.parametrize(
    "text, replaced",
    [
        ("Creatinine 0.6 0.9 1.2 1.3 1.1 1.0", "Creatinine [PHONE]"),
        ("Glucose 210 180 95 88", "Glucose [PHONE]"),
        ("0.250 0.300 0.45 0.5", "[PHONE]"),
        ("0.250180 95 88", "[PHONE]"),
        ("+1.5 2.5 3.5 4.5", "[PHONE]"),
        ("Na+ 140 138 142 139", "Na[PHONE]"),
        ("08:00 120 80 72 98", "08:[PHONE]"),
        ("08.00 120 80 72 98", "[PHONE]"),
        ("8,00 120 80 72 98", "[PHONE]"),
        ("20.11.2026 120 80 72 98 4", "20.11.2026 [PHONE]"),  # ten digits beside the date
    ],
)
def test_accepted_cost_a_long_series_of_values_becomes_a_phone_label(text, replaced):
    assert redact(text) == replaced


# --- time ---

MEASURE = f"""
import json, time
from src.core.pii import Redactor
from src.core.testing import make_ctx

redact = Redactor(lambda _: ()).for_tenant(make_ctx("Clinic_A", "CLOUD_NIM"))
seconds = []
for unit in ["1", "1 ", "1,", "+1", "00 ", "(", "+", ",", " ", "(1)", "{VALID_ID} ", "{VALID_ID}((",
             "A-0001 ", "20.11.2026 ", "20.11.2026 14:30 ", "20.11.2026" + " " * 999]:
    text = (unit * 100_000)[:100_000]
    for run in (text, "12345678" + text, "{VALID_ID}" + text, text + "x"):
        began = time.process_time()
        redact(run)
        seconds.append((ascii(run[:24] + "..." + run[-4:]), time.process_time() - began))
print(json.dumps(seconds))
"""


def test_a_run_of_100000_characters_takes_under_a_second():
    command = [sys.executable, "-c", MEASURE]

    child = subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=HANG_S, check=True)

    seconds = json.loads(child.stdout)
    assert seconds and [(run, taken) for run, taken in seconds if taken >= MAX_RUN_S] == []
