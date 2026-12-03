"""Deterministic test doubles for the ports, shared by every test suite."""

import hashlib
import math
import re
from typing import Any

from src.core.errors import LLMUnavailableError
from src.core.ports import Embedder, LLMClient
from src.core.schemas import TenantContext

_WORD = re.compile(r"\w+")
_HASH_BYTES = 8


class FakeLLM(LLMClient):
    """Answers with the given replies in order and records every call in `calls`.

    Chat calls record ctx, messages, json_mode and max_tokens; vision calls record ctx, prompt,
    image_bytes and mime. A call made after the replies run out is recorded, then raises
    LLMUnavailableError.
    """

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        ctx: TenantContext,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        max_tokens: int = 1024,
    ) -> str:
        record = {
            "ctx": ctx,
            "messages": [dict(message) for message in messages],
            "json_mode": json_mode,
            "max_tokens": max_tokens,
        }
        self.calls.append(record)
        return self._next_reply()

    def chat_vision(self, ctx: TenantContext, prompt: str, image_bytes: bytes, mime: str) -> str:
        self.calls.append({"ctx": ctx, "prompt": prompt, "image_bytes": image_bytes, "mime": mime})
        return self._next_reply()

    def _next_reply(self) -> str:
        if not self._replies:
            raise LLMUnavailableError("The language model has no reply.")
        return self._replies.pop(0)


class HashEmbedder(Embedder):
    """Bag-of-words embedder: each lower-cased word adds 1 to the bucket its hash picks.

    Vectors are L2-normalised and identical in every process. A text with no words is hashed whole,
    so every vector has length 1.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        counts = [0.0] * self.dim
        for token in _WORD.findall(text.lower()) or [text]:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=_HASH_BYTES).digest()
            counts[int.from_bytes(digest, "big") % self.dim] += 1.0
        norm = math.sqrt(sum(count * count for count in counts))
        return [count / norm for count in counts]


def make_ctx(tenant: str = "Clinic_A", mode: str = "AIRGAPPED_LOCAL") -> TenantContext:
    """Builds a validated TenantContext for tests; its trace_id is always "test-trace"."""
    return TenantContext(tenant_id=tenant, trace_id="test-trace", mode=mode)
