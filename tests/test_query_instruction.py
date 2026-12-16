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


def test_every_call_sends_the_same_model_settings():
    """A different num_ctx would make Ollama reload the model."""
    calls = []

    class Client:
        def embed(self, **kwargs):
            calls.append({k: v for k, v in kwargs.items() if k not in ("model", "input")})
            return {"embeddings": [[1.0, 0.0]]}

    embedder = Embedder(num_ctx=4096, keep_alive=-1)
    embedder._client = Client()
    embedder.embed("a")
    embedder.embed_batch(["a"])
    assert calls == [{"options": {"num_batch": 512, "num_ctx": 4096}, "keep_alive": -1}] * 2


def test_configured_model_settings_reach_the_embedder():
    cfg, embedder = load_config(), get_embedder()
    assert (embedder._num_ctx, embedder._keep_alive) == (cfg.embedding_num_ctx, cfg.embedding_keep_alive) == (4096, -1)
