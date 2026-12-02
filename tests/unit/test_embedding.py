import fastembed
import numpy as np
import pytest

from src.core.embedding import FastEmbedder

DIM = 384


@pytest.fixture
def loads(monkeypatch):
    """Stands in for fastembed's model (nothing is downloaded); the arguments of each load are recorded."""
    recorded = []

    class FakeTextEmbedding:
        def __init__(self, **kwargs):
            recorded.append(kwargs)

        def embed(self, documents):
            for text in documents:
                yield np.full(DIM, float(len(text)), dtype=np.float32)

    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    return recorded


def test_the_dimension_is_known_without_loading_the_model(loads):
    assert FastEmbedder().dim == DIM
    assert loads == []


def test_one_plain_vector_per_text_in_order(loads):
    vectors = FastEmbedder().embed(["abc", "a", "ab"])

    assert vectors == [[3.0] * DIM, [1.0] * DIM, [2.0] * DIM]
    assert all(type(vector) is list and type(vector[0]) is float for vector in vectors)


def test_no_text_gives_no_vector(loads):
    assert FastEmbedder().embed([]) == []


def test_the_model_is_bge_small_on_the_cpu_and_is_loaded_once(loads):
    embedder = FastEmbedder()

    embedder.embed(["a"])
    embedder.embed(["b"])

    assert loads == [{"model_name": "BAAI/bge-small-en-v1.5", "providers": ["CPUExecutionProvider"]}]
