"""Tests for search.reranker.Reranker (Phase 3, DD-17, FD-75...FD-77)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from llm.base import GenerationResult
from search import reranker as reranker_module
from search.reranker import Reranker, _parse_ranking
from store.chromadb_store import SearchResult


def _results(texts: list[str]) -> list[SearchResult]:
    return [SearchResult(text=t, metadata={"n": i}, distance=0.01 * i, collection="c") for i, t in enumerate(texts)]


@pytest.fixture()
def client(monkeypatch) -> MagicMock:
    mock = MagicMock()
    monkeypatch.setattr(reranker_module, "create_client", lambda spec, reasoning_effort=None: mock)
    return mock


def _rerank(client: MagicMock, answer: str, texts: list[str]) -> list[str]:
    client.generate.return_value = GenerationResult(text=answer)
    return [r.text for r in Reranker("openai/m").rerank("query", _results(texts))]


def test_picked_passages_come_first_and_the_rest_keep_their_order(client):
    assert _rerank(client, "[3, 1]", ["a", "b", "c", "d"]) == ["c", "a", "b", "d"]


def test_original_objects_are_returned(client):
    client.generate.return_value = GenerationResult(text="[2, 1]")
    results = _results(["a", "b"])
    out = Reranker("openai/m").rerank("query", results)
    assert out[0] is results[1] and out[1] is results[0]


def test_every_passage_is_shown_in_full_with_its_number(client):
    texts = [f"text-{i} " + "x" * 3000 for i in range(50)]
    _rerank(client, "[1]", texts)
    prompt = client.generate.call_args.kwargs["prompt"]
    assert prompt.startswith("Search query: query\n\n")
    assert "JSON array of the 10 best passage numbers" in prompt
    assert all(f"[{i + 1}]\n{t}" in prompt for i, t in enumerate(texts))
    client.generate.assert_called_once()


def test_passages_beyond_the_limit_stay_behind(client):
    texts = [f"t{i}" for i in range(60)]
    out = _rerank(client, "[50, 51]", texts)  # 51 was never shown
    assert out == ["t49"] + texts[:49] + texts[50:]
    assert "\n\n[51]\n" not in client.generate.call_args.kwargs["prompt"]


def test_copies_of_a_text_are_judged_once(client):
    """Picked copies move up together; the others keep their own places."""
    assert _rerank(client, "[3]", ["a", "b", "c", "a", "c"]) == ["c", "c", "a", "b", "a"]
    assert client.generate.call_args.kwargs["prompt"].count("\n\n[") == 3


def test_nothing_to_rank_skips_the_model(client):
    assert _rerank(client, "", ["a", "a"]) == ["a", "a"]
    assert _rerank(client, "", []) == []
    client.generate.assert_not_called()


@pytest.mark.parametrize("answer", ["", "no idea", "[]", "[99]", "I considered [2]. Final answer: []"])
def test_unusable_answer_raises(client, answer):
    with pytest.raises(RuntimeError, match="no ranking"):
        _rerank(client, answer, ["a", "b"])


@pytest.mark.parametrize("answer, expected", [
    ("[2, 1]", [1, 0]),
    ("Passages [1] and [2] fit.\n```json\n[3, 2]\n```", [2, 1]),  # the last list is the answer
    ("[2, 2, 0, 9, 1]", [1, 0]),  # duplicate and out-of-range numbers
    ("[\n  3,\n  1\n]", [2, 0]),
])
def test_parse_ranking(answer, expected):
    assert _parse_ranking(answer, 3) == expected
