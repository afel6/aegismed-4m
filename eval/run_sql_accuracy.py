"""Execution accuracy of the NL-to-SQL path on eval/data/sql_questions.jsonl.

Owner: M6. What it must do is in docs/tasks/M6.md.

For each question, under the asking clinic's TenantContext, the predicted rows come from answer_sql_question
and the gold rows from run_sql(ctx, gold_sql), so both pass the same guard and row-level security. A question
is correct when execution_match holds. A refused prediction counts as wrong; a model that cannot answer stops
the run, because a score without the model means nothing.

Run, with Postgres seeded by M2's loader and the model of MODE reachable (see .env):

    python -m eval.run_sql_accuracy
"""

import json
from pathlib import Path

from src.core.errors import UnsafeSQLError
from src.core.ports import LLMClient, RunSQL
from src.core.schemas import Mode, TenantContext
from src.sql.tenant_sql_charts import answer_sql_question, execution_match

QUESTIONS_PATH = Path("eval/data/sql_questions.jsonl")
RESULTS_DIR = Path("eval/results")
RESULT_FILE = "sql_accuracy.json"


def run_sql_accuracy(
    questions_path: Path, llm: LLMClient, run_sql: RunSQL, out_dir: Path
) -> dict[str, float]:
    """Scores every question of the set; writes out_dir / "sql_accuracy.json", returns the scores.

    Each question's context carries the MODE of the settings (.env), so the model router asks the model of the
    mode being measured.
    """
    from src.core.settings import get_settings

    return _score(questions_path, llm, run_sql, out_dir, mode=get_settings().MODE)


def _score(
    questions_path: Path, llm: LLMClient, run_sql: RunSQL, out_dir: Path, mode: Mode
) -> dict[str, float]:
    questions = _read_questions(questions_path)
    correct = 0
    for question in questions:
        trace_id = f"sql-accuracy-{question['id']}"
        ctx = TenantContext(tenant_id=question["tenant_id"], trace_id=trace_id, mode=mode)
        gold = run_sql(ctx, question["gold_sql"]).rows
        try:
            predicted = answer_sql_question(ctx, question["question"], llm, run_sql)
        except UnsafeSQLError as refusal:
            _report(question["id"], "REFUSED", str(refusal))
            continue
        # LLMUnavailableError is not caught: it stops the run.
        if execution_match(predicted.rows, gold):
            correct += 1
            _report(question["id"], "OK", predicted.sql_executed)
        else:
            _report(question["id"], "WRONG", predicted.sql_executed)
    scores = {
        "execution_accuracy": correct / len(questions) if questions else 0.0,
        "questions": len(questions),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RESULT_FILE).write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return scores


def _read_questions(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _report(question_id: str, outcome: str, detail: str) -> None:
    """One line per question, so the misses can be read for report Section 5.5."""
    print(f"{question_id}\t{outcome}\t{detail}")


def main() -> None:
    """Scores the set with M1's model router and guarded runner, in the MODE of the settings."""
    from src.core.llm_router import LLMRouter
    from src.core.settings import settings_or_exit
    from src.core.sql_runner import make_run_sql

    settings = settings_or_exit()
    llm, run_sql = LLMRouter(settings), make_run_sql(settings.POSTGRES_URL)
    scores = run_sql_accuracy(QUESTIONS_PATH, llm, run_sql, RESULTS_DIR)
    print(f"mode={settings.MODE} " + " ".join(f"{key}={value}" for key, value in scores.items()))


if __name__ == "__main__":
    main()
