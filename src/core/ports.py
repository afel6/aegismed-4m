"""Interfaces the pipeline depends on. Real clients and the doubles in src/core/testing.py implement them."""

from collections.abc import Callable
from typing import Protocol

from src.core.schemas import SQLResult, TenantContext


class LLMClient(Protocol):
    """Chat model behind one OpenAI-compatible endpoint; raises LLMUnavailableError when it cannot answer."""

    def chat(
        self,
        ctx: TenantContext,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        max_tokens: int = 1024,
    ) -> str:
        """Returns the assistant's reply text for the chat messages."""
        ...

    def chat_vision(self, ctx: TenantContext, prompt: str, image_bytes: bytes, mime: str) -> str:
        """Returns the reply text for a prompt about one image."""
        ...


class Embedder(Protocol):
    """Turns texts into vectors of length `dim`."""

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Returns one vector per text, in input order."""
        ...


# Runs one SQL statement for the context's tenant. The SQL guard and row-level security
# live inside, so callers cannot bypass them; raises UnsafeSQLError when the guard refuses.
RunSQL = Callable[[TenantContext, str], SQLResult]
