"""Draws the 10 lab-report images and writes their ground truth to eval/data/lab_reports/.

Owner: M4. What it must write is in docs/tasks/M4.md.
Run from the repo root as: python scripts/make_lab_images.py
"""

import sys
from pathlib import Path

# Run as a file, Python puts scripts/ on the import path, not the repo root; this lets the script import src.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    """Writes the 10 PNG lab reports and ground_truth.json."""
    raise NotImplementedError("M4: see docs/tasks/M4.md")


if __name__ == "__main__":
    main()
