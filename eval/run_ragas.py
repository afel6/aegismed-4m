"""RAGAS evaluation of the Vanilla RAG baseline and AegisMed retrieval on eval/data/rag_questions.jsonl.

Owner: M3. What it must do is in docs/tasks/M3.md.
"""

from pathlib import Path
from typing import Literal


def run_ragas(
    questions_path: Path, system: Literal["vanilla", "aegismed"], out_dir: Path
) -> dict[str, float]:
    """Scores one system on the question set; writes out_dir / f"ragas_{system}.json", returns the scores."""
    raise NotImplementedError("M3: see docs/tasks/M3.md")
