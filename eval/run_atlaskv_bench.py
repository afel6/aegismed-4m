"""Prompt size and answer latency with the graph context pruned or not (AtlasKV-inspired (AtlasKV-lite)).

Run ``python -m eval.run_atlaskv_bench`` to write eval/results/atlaskv_cloud.json: for each question the
triples within 2 hops of the entities it names, once cut to the best 12 ("pruned") and once with every one
("full"), the size of each knowledge text and prompt, and the time the cloud model needs to answer.
No VRAM is measured and no key-value cache is trained or injected: the triples go into the prompt as text.
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

from eval.bench_common import (
    CLOUD,
    cloud_llm,
    error_name,
    fail,
    run_info,
    stop_reason,
    summary_ms,
    write_json,
)
from src.atlaskv.context import KnowledgeContext
from src.core.constants import TENANTS
from src.core.errors import AegisError
from src.core.llm_router import MAX_PROMPT_CHARS
from src.core.ports import LLMClient
from src.core.schemas import TenantContext, Triple
from src.core.settings import settings_or_exit
from src.kg.build_triples import load_triples
from src.pipeline.prompt import answer_messages

DEFAULT_TRIPLES = Path("data/med_triples.parquet")
DEFAULT_QUESTIONS = Path("eval/data/atlaskv_questions.jsonl")
DEFAULT_OUT = Path("eval/results/atlaskv_cloud.json")
HOPS = 2
TOP_K = 12
NAME = "AtlasKV-inspired (AtlasKV-lite)"
VARIANTS = ("pruned", "full")
SIZE_KEYS = ("triples", "chars", "sent_chars")
MS_PER_S = 1000
NOTE = (
    "No VRAM was measured. The Kaggle KV-cache experiment was dropped: the triples go into the prompt as "
    "text, no key-value cache is trained or injected. 'full' = every triple within HOPS hops; the prompt "
    "builder cuts the knowledge block to MAX_PROMPT_CHARS, so sent_chars is what reached the model."
)


def load_questions(path: Path) -> list[dict]:
    """Reads one question object (id, tenant_id, question) per non-empty line; ValueError on a bad line."""
    questions = []
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if text.strip():
            questions.append(_parse_question(text, number))
    return questions


def _parse_question(text: str, number: int) -> dict:
    try:
        item = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Line {number} is not valid JSON.") from error
    if not isinstance(item, dict):
        raise ValueError(f"Line {number} is not an object.")
    if not isinstance(item.get("id"), str):
        raise ValueError(f"Line {number} has no text id.")
    if item.get("tenant_id") not in TENANTS:
        raise ValueError(f"Line {number} has an unknown tenant_id.")
    if not isinstance(item.get("question"), str) or not item["question"]:
        raise ValueError(f"Line {number} has no question text.")
    return {"id": item["id"], "tenant_id": item["tenant_id"], "question": item["question"]}


def _ask(
    knowledge: KnowledgeContext,
    ctx: TenantContext,
    question: str,
    top_k: int,
    llm: LLMClient,
    clock: Callable[[], float],
) -> dict:
    found, text = knowledge.for_question(ctx, question, None, hops=HOPS, top_k=top_k)
    messages = answer_messages(question, knowledge=text)
    sent_chars = sum(len(m["content"]) for m in messages)
    entry = {"triples": len(found), "chars": len(text), "sent_chars": sent_chars}
    started = clock()
    try:
        reply = llm.chat(ctx, messages)
    except Exception as error:  # deliberate: the kind of failure is recorded and the run goes on
        entry["error"] = error_name(error)
        reply = None
    entry["latency_ms"] = (clock() - started) * MS_PER_S
    if reply is not None:
        entry["reply_chars"] = len(reply)
    return entry


def _summary(entries: list[dict]) -> dict:
    result = {}
    for key in SIZE_KEYS:
        spread = summary_ms([e[key] for e in entries])
        result[key] = {"mean": spread["mean"], "median": spread["median"]}
    result["latency_ms"] = summary_ms([e["latency_ms"] for e in entries if "error" not in e])
    result["n_failed"] = sum("error" in e for e in entries)
    return result


def atlaskv_bench(
    triples: list[Triple],
    questions: list[dict],
    llm: LLMClient,
    out: Path,
    run: dict,
    model: str,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Asks each question with a pruned and a full knowledge text, writes the result to out and returns it."""
    started = clock()
    knowledge = KnowledgeContext(triples)
    build_ms = (clock() - started) * MS_PER_S
    top_ks = {"pruned": TOP_K, "full": len(triples)}
    entries = []
    for q in questions:
        ctx = TenantContext(tenant_id=q["tenant_id"], trace_id=f"atlaskv-bench-{q['id']}", mode=CLOUD)
        variants = {v: _ask(knowledge, ctx, q["question"], top_ks[v], llm, clock) for v in VARIANTS}
        entries.append({"id": q["id"], "tenant_id": q["tenant_id"], **variants})
    result = {
        "benchmark": "atlaskv_cloud",
        "name": NAME,
        "vram_measured": False,
        "kaggle_kv_cache_experiment": "dropped",
        "note": NOTE,
        "model": model,
        "mode": CLOUD,
        "hops": HOPS,
        "top_k": TOP_K,
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "n_triples": len(triples),
        "n_questions": len(questions),
        "build_ms": build_ms,
        "summary": {v: _summary([e[v] for e in entries]) for v in VARIANTS},
        "questions": entries,
        "run": run,
    }
    write_json(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triples", type=Path, default=DEFAULT_TRIPLES)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        questions = load_questions(args.questions)
        triples = load_triples(args.triples)
        settings = settings_or_exit()
        llm = cloud_llm(settings, vision=False)
        result = atlaskv_bench(triples, questions, llm, args.out, run_info(), settings.NIM_CHAT_MODEL)
    except (OSError, ValueError, AegisError) as error:
        fail(f"The AtlasKV-lite benchmark could not run or be written: {stop_reason(error)}.")
    print(f"{result['n_questions']} questions, {result['n_triples']} triples -> {args.out.as_posix()}")


if __name__ == "__main__":
    main()
