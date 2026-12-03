"""Draws the 10 lab-report images and writes their ground truth to eval/data/lab_reports/.

Owner: M4. What it must write is in docs/tasks/M4.md.
Run from the repo root as: python scripts/make_lab_images.py
"""

import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

# Run as a file, Python puts scripts/ on the import path, not the repo root; this lets the script import src.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from src.core.constants import BIOMARKER_UNITS, REF_RANGES, TENANT_NAMES, TENANT_PREFIX, TENANTS  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1] / "eval" / "data" / "lab_reports"
SEED = 4
N_REPORTS = 10
WIDTH, HEIGHT = 1100, 760
# Decimals each biomarker is printed with, as a lab would.
DECIMALS = {"Hemoglobin": 1, "WBC": 1, "Glucose": 0, "Creatinine": 2, "HbA1c": 1}
# Left edge of each table column: wide gaps so OCR keeps name, value and unit apart.
COLUMNS = {"Test": 60, "Result": 340, "Unit": 560, "Reference range": 800}


def _value(rng: random.Random, name: str, band: str) -> float:
    """A value below, inside or above the reference range of name, rounded as the report prints it."""
    low, high = REF_RANGES[name]
    span = high - low
    if band == "LOW":
        number = rng.uniform(low - 0.4 * span, low - 0.05 * span)
    elif band == "HIGH":
        number = rng.uniform(high + 0.05 * span, high + 0.6 * span)
    else:
        number = rng.uniform(low + 0.1 * span, high - 0.1 * span)
    number = round(max(number, 0.1), DECIMALS[name])
    return int(number) if DECIMALS[name] == 0 else number


def _reports(rng: random.Random) -> list[dict]:
    """The 10 ground-truth entries: 5 per clinic, every flag band used for every biomarker."""
    names = list(BIOMARKER_UNITS)
    bands = ["LOW", "NORMAL", "HIGH"]
    entries = []
    for index in range(N_REPORTS):
        tenant = TENANTS[index % len(TENANTS)]
        patient_ref = f"{TENANT_PREFIX[tenant]}-{rng.randint(1, 120):04d}"
        report_date = date(2026, 11, 1) + timedelta(days=rng.randint(0, 29))
        # lab_05.png shows 3 of the 5 biomarkers and lab_10.png shows 4, as partial panels would.
        shown = names if index not in (4, 9) else rng.sample(names, k=3 if index == 4 else 4)
        biomarkers = []
        for position, name in enumerate(names):
            if name not in shown:
                continue
            band = bands[(index + position) % 3]
            biomarkers.append({"name": name, "value": _value(rng, name, band), "unit": BIOMARKER_UNITS[name]})
        entries.append(
            {
                "file": f"lab_{index + 1:02d}.png",
                "tenant_id": tenant,
                "patient_ref": patient_ref,
                "report_date": report_date.isoformat(),
                "biomarkers": biomarkers,
            }
        )
    return entries


def _format(name: str, value: float) -> str:
    return f"{value:.{DECIMALS[name]}f}"


def _draw(entry: dict) -> Image.Image:
    """One lab report showing exactly the values of entry."""
    title_font = ImageFont.load_default(size=34)
    font = ImageFont.load_default(size=28)
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)

    # Pillow's built-in font has no glyph for the Turkish dotted capital I, so it is drawn as a plain I.
    clinic = TENANT_NAMES[entry["tenant_id"]].replace("İ", "I")
    draw.text((60, 40), clinic, font=title_font, fill="black")
    draw.text((60, 90), "Laboratory Report", font=font, fill="black")
    draw.text((60, 160), f"Patient ID:   {entry['patient_ref']}", font=font, fill="black")
    draw.text((600, 160), f"Date:   {entry['report_date']}", font=font, fill="black")
    draw.line((60, 220, WIDTH - 60, 220), fill="black", width=2)

    for title, x in COLUMNS.items():
        draw.text((x, 240), title, font=font, fill="black")
    draw.line((60, 285, WIDTH - 60, 285), fill="gray", width=1)

    y = 310
    for biomarker in entry["biomarkers"]:
        name = biomarker["name"]
        low, high = REF_RANGES[name]
        draw.text((COLUMNS["Test"], y), name, font=font, fill="black")
        draw.text((COLUMNS["Result"], y), _format(name, biomarker["value"]), font=font, fill="black")
        draw.text((COLUMNS["Unit"], y), biomarker["unit"], font=font, fill="black")
        draw.text((COLUMNS["Reference range"], y), f"{low} - {high}", font=font, fill="black")
        y += 60

    footer = "Synthetic report for testing. Not real patient data."
    draw.text((60, HEIGHT - 70), footer, font=font, fill="gray")
    return image


def main() -> None:
    """Writes the 10 PNG lab reports and ground_truth.json."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.png"):
        old.unlink()
    entries = _reports(random.Random(SEED))
    for entry in entries:
        _draw(entry).save(OUT_DIR / entry["file"], format="PNG", optimize=True)
    text = json.dumps(entries, indent=2, ensure_ascii=False) + "\n"
    (OUT_DIR / "ground_truth.json").write_text(text, encoding="utf-8")
    print(f"Wrote {len(entries)} images and ground_truth.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
