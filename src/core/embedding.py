"""The service's text embedder: a small English model that runs on the CPU in both modes."""

from functools import cached_property
from typing import Any

from src.core.ports import Embedder

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class FastEmbedder(Embedder):
    """bge-small-en-v1.5 through fastembed, loaded at the first `embed`.

    The first load on a machine downloads the model into fastembed's cache; later loads read it from there.
    """

    dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    @cached_property
    def _model(self) -> Any:
        from fastembed import TextEmbedding  # slow to import, so only when a text is embedded

        return TextEmbedding(model_name=MODEL_NAME, providers=["CPUExecutionProvider"])
