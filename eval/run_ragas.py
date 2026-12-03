"""RAGAS evaluation of the Vanilla RAG baseline and AegisMed retrieval on eval/data/rag_questions.jsonl.

Owner: M3. What it must do is in docs/tasks/M3.md.

Both systems share the collection, the embedder, k and the answer prompt; only the tenant filter differs.
The NIM chat model writes every answer and judges it. The corpus must already be in Qdrant at QDRANT_URL
(scripts/bootstrap.py indexes it). Settings come from the environment and the `.env` of the working folder.
"""

import asyncio
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.core.constants import TENANTS
from src.core.schemas import Passage, TenantContext
from src.core.settings import settings_or_exit
from src.rag.tenant_rag import DEFAULT_COLLECTION, DEFAULT_K

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from src.core.ports import Embedder
    from src.core.settings import Settings

SYSTEMS = ("vanilla", "aegismed")
METRICS = ("faithfulness", "answer_relevancy", "context_precision")
N_QUESTIONS = 30
QUESTION_KEYS = frozenset({"id", "tenant_id", "question", "ground_truth"})
QDRANT_TIMEOUT_S = 30
JUDGE_TIMEOUT_S = 120.0
ANSWER_MAX_TOKENS = 512
ANSWER_PROMPT = (
    "You are a clinical assistant. Answer the question using only the numbered passages. "
    "If they do not answer it, say so. Keep the answer under five sentences."
)


def load_questions(path: Path) -> list[dict[str, str]]:
    """The rows of the question file; ValueError names the first line that breaks the format."""
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    # Split on "\n" only: JSON strings may hold U+2028 and other characters splitlines() breaks at.
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines[-1] == "":
        lines = lines[:-1]
    for number, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"line {number} of {path.name} is not JSON") from None
        if not isinstance(row, dict) or set(row) != QUESTION_KEYS:
            keys = sorted(QUESTION_KEYS)
            raise ValueError(f"line {number} of {path.name} must have exactly the keys {keys}")
        if not all(isinstance(value, str) and value.strip() for value in row.values()):
            raise ValueError(f"line {number} of {path.name} has a blank or non-text value")
        if row["tenant_id"] not in TENANTS:
            raise ValueError(f"line {number} of {path.name} names an unknown clinic")
        if row["id"] in seen:
            raise ValueError(f"line {number} of {path.name} repeats the id {row['id']!r}")
        seen.add(row["id"])
        rows.append(row)
    if len(rows) != N_QUESTIONS:
        raise ValueError(f"{path.name} must hold exactly {N_QUESTIONS} questions, not {len(rows)}")
    return rows


def mean_scores(per_question: list[dict[str, float]]) -> dict[str, float]:
    """The mean of each metric over the questions.

    ValueError when there is no score, or one is missing or not a finite number.
    """
    if not per_question:
        raise ValueError("no scores to average")
    for scores in per_question:
        if not all(isinstance(scores.get(name), float) and math.isfinite(scores[name]) for name in METRICS):
            raise ValueError("the judge returned no usable score for a question")
    return {name: sum(scores[name] for scores in per_question) / len(per_question) for name in METRICS}


def write_scores(scores: dict[str, float], system: str, out_dir: Path) -> Path:
    """Writes the scores to out_dir / f"ragas_{system}.json", creating out_dir when it is missing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ragas_{system}.json"
    path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return path


def run_ragas(
    questions_path: Path, system: Literal["vanilla", "aegismed"], out_dir: Path
) -> dict[str, float]:
    """Scores one system on the question set; writes out_dir / f"ragas_{system}.json", returns the scores."""
    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}")
    try:
        questions = load_questions(questions_path)
    except OSError as error:
        raise SystemExit(f"The question file could not be read: {error.strerror}.") from None
    except (UnicodeDecodeError, ValueError) as error:
        raise SystemExit(f"The question file is not valid: {error}.") from None
    settings = settings_or_exit()
    if not settings.NVIDIA_NIM_API_KEY.get_secret_value():
        raise SystemExit(
            "NVIDIA_NIM_API_KEY is not set: put your NIM key in .env before running the evaluation."
        )
    client = _qdrant(settings)
    if not _collection_ready(client):
        raise SystemExit(
            f"Qdrant has no '{DEFAULT_COLLECTION}' collection: "
            "run scripts/bootstrap.py to index the corpus first."
        )

    from src.core.embedding import FastEmbedder  # slow to import, so only for a real run

    embedder = FastEmbedder()
    samples = [_answer(settings, client, embedder, system, row) for row in questions]
    per_question = asyncio.run(_judge_all(settings, embedder, samples))
    scores = mean_scores(per_question)
    write_scores(scores, system, out_dir)
    return scores


def _qdrant(settings: "Settings") -> "QdrantClient":
    from qdrant_client import QdrantClient

    return QdrantClient(url=settings.QDRANT_URL, timeout=QDRANT_TIMEOUT_S, check_compatibility=False)


def _collection_ready(client: "QdrantClient") -> bool:
    """True when the collection exists; Qdrant out of reach ends the run with one plain line."""
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    try:
        return client.collection_exists(DEFAULT_COLLECTION)
    except ResponseHandlingException:
        raise SystemExit(
            "Qdrant does not answer at QDRANT_URL: start it with `docker compose up -d qdrant`."
        ) from None
    except UnexpectedResponse as error:
        raise SystemExit(f"Qdrant at QDRANT_URL refused the request (HTTP {error.status_code}).") from None


def _retrieve(
    client: "QdrantClient", embedder: "Embedder", system: str, ctx: TenantContext, question: str
) -> list[Passage]:
    from eval.baselines.vanilla_rag import vanilla_search
    from src.rag.tenant_rag import TenantRAG

    if system == "vanilla":
        return vanilla_search(client, embedder, question, k=DEFAULT_K)
    return TenantRAG(client, embedder).search(ctx, question, k=DEFAULT_K).passages


def answer_messages(question: str, contexts: list[str]) -> list[dict[str, str]]:
    """The answer prompt, the passages in a message of their own before the question.

    The router keeps a prompt under MAX_PROMPT_CHARS by cutting the messages between the system prompt and the
    last one, as src/pipeline/prompt.py lays them out; passages in the question's message could not be cut.
    """
    numbered = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(contexts, start=1))
    return [
        {"role": "system", "content": ANSWER_PROMPT},
        {"role": "user", "content": f"Passages:\n{numbered}"},
        {"role": "user", "content": f"Question: {question}"},
    ]


def _answer(
    settings: "Settings", client: "QdrantClient", embedder: "Embedder", system: str, row: dict[str, str]
) -> dict[str, Any]:
    """Retrieves the contexts for one question and has the NIM chat model answer from them."""
    from src.core.errors import LLMUnavailableError
    from src.core.llm_router import LLMRouter

    ctx = TenantContext(tenant_id=row["tenant_id"], trace_id=f"ragas-{row['id']}", mode="CLOUD_NIM")
    contexts = [passage.text for passage in _retrieve(client, embedder, system, ctx, row["question"])]
    try:
        answer = LLMRouter(settings).chat(
            ctx, answer_messages(row["question"], contexts), max_tokens=ANSWER_MAX_TOKENS
        )
    except LLMUnavailableError as error:
        raise SystemExit(f"Question {row['id']}: {error}") from None
    return {"row": row, "contexts": contexts, "answer": answer}


def judge_args(settings: "Settings") -> dict[str, Any]:
    """The judge's extra request arguments: thinking off when the router turns it off for NIM chat.

    Thinking off, so the judge's reply tokens go to its JSON, not to a reasoning trace.
    """
    if not settings.NIM_DISABLE_THINKING:
        return {}
    return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


async def _judge_all(
    settings: "Settings", embedder: "Embedder", samples: list[dict[str, Any]]
) -> list[dict[str, float]]:
    """Scores every sample with the three RAGAS metrics, the NIM chat model as judge, one sample at a time."""
    import instructor
    from instructor.core.exceptions import InstructorError
    from openai import APIError, AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, Faithfulness

    judge_client = AsyncOpenAI(
        base_url=settings.NIM_BASE_URL,
        api_key=settings.NVIDIA_NIM_API_KEY.get_secret_value(),
        timeout=JUDGE_TIMEOUT_S,
    )
    judge = llm_factory(
        settings.NIM_CHAT_MODEL, client=judge_client, mode=instructor.Mode.JSON, **judge_args(settings)
    )
    faithfulness = Faithfulness(llm=judge)
    relevancy = AnswerRelevancy(llm=judge, embeddings=_ragas_embeddings(embedder))
    precision = ContextPrecision(llm=judge)
    results = []
    for sample in samples:
        row, contexts, answer = sample["row"], sample["contexts"], sample["answer"]
        try:
            scored = await _score(faithfulness, relevancy, precision, row, contexts, answer)
        except (APIError, InstructorError) as error:
            failure = type(error).__name__
            raise SystemExit(f"Question {row['id']}: the judge model failed ({failure}).") from None
        results.append({name: _as_float(result.value) for name, result in scored.items()})
    return results


async def _score(
    faithfulness: Any, relevancy: Any, precision: Any, row: dict[str, str], contexts: list[str], answer: str
) -> dict[str, Any]:
    question = row["question"]
    return {
        "faithfulness": await faithfulness.ascore(
            user_input=question, response=answer, retrieved_contexts=contexts
        ),
        "answer_relevancy": await relevancy.ascore(user_input=question, response=answer),
        "context_precision": await precision.ascore(
            user_input=question, reference=row["ground_truth"], retrieved_contexts=contexts
        ),
    }


def _as_float(value: Any) -> float:
    return float(value) if isinstance(value, int | float) else math.nan


def _ragas_embeddings(embedder: "Embedder") -> Any:
    """The service's embedder behind RAGAS's embedding interface, so answer relevancy runs on this machine."""
    from ragas.embeddings.base import BaseRagasEmbedding

    class _Embeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return embedder.embed([text])[0]

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

    return _Embeddings()
