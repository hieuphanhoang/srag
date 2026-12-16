"""Search queries get the configured instruction; documents never do."""

from __future__ import annotations

from core.config import load_config
from core.embedding import Embedder, get_embedder


class FakeClient:
    def __init__(self) -> None:
        self.inputs: list = []

    def embed(self, model, input, options):
        self.inputs.append(input)
        n = len(input) if isinstance(input, list) else 1
        return {"embeddings": [[1.0, 0.0]] * n}


def _embedder(instruction: str) -> tuple[Embedder, FakeClient]:
    embedder = Embedder(query_instruction=instruction)
    embedder._client = client = FakeClient()
    return embedder, client


def test_instruction_is_added_to_queries_only():
    embedder, client = _embedder("Find it")
    embedder.embed_query("flash erase")
    embedder.embed("flash erase")
    embedder.embed_batch(["flash erase"])
    assert client.inputs == ["Instruct: Find it\nQuery:flash erase", "flash erase", ["flash erase"]]


def test_no_instruction_leaves_query_unchanged():
    embedder, client = _embedder("")
    embedder.embed_query("flash erase")
    assert client.inputs == ["flash erase"]


def test_configured_instruction_reaches_the_embedder():
    instruction = load_config().embedding_query_instruction
    assert instruction
    assert get_embedder()._query_instruction == instruction
