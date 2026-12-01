"""Execution accuracy of the NL-to-SQL path on eval/data/sql_questions.jsonl.

Owner: M6. What it must do is in docs/tasks/M6.md.
"""

from pathlib import Path

from src.core.ports import LLMClient, RunSQL


def run_sql_accuracy(
    questions_path: Path, llm: LLMClient, run_sql: RunSQL, out_dir: Path
) -> dict[str, float]:
    """Scores every question of the set; writes out_dir / "sql_accuracy.json", returns the scores."""
    raise NotImplementedError("M6: see docs/tasks/M6.md")
