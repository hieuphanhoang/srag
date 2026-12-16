"""SRAG Search Reranker — LLM-based reranking (DD-17, FD-75…FD-77).

Shows a chat model the query and all candidate passages at once and asks for
the best ones in order. Chunks the model does not pick keep their original
order behind the picked ones.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from llm.factory import create_client

logger = logging.getLogger(__name__)

# The values below were measured together on this project's own index: the best
# of 50 passages at full length. Re-measure before changing the prompt or them.
MAX_PASSAGES = 50
MAX_PASSAGE_CHARS = 6000
PICKS = 10
MAX_TOKENS = 6000  # includes the model's reasoning


class Reranker:
    """Orders search results with a chat model.

    Parameters
    ----------
    llm_spec : str
        Model as ``"provider/model"`` (config.yaml ``llm.rerank``).
    reasoning_effort : str | None
        How long the model may think first (config.yaml ``llm.rerank_effort``).
    """

    def __init__(self, llm_spec: str, reasoning_effort: str | None = None) -> None:
        self._client = create_client(llm_spec, reasoning_effort=reasoning_effort)

    def rerank(self, query: str, results: list[Any]) -> list[Any]:
        """Return *results* (objects with a ``text``), most relevant first.

        Nothing is dropped, and the returned objects are the ones passed in.

        Raises
        ------
        RuntimeError
            If the model cannot be reached or gives no usable ranking.
        """
        # The same text can be indexed in several folders: judge it once.
        passages = list(dict.fromkeys(r.text for r in results))[:MAX_PASSAGES]
        if len(passages) < 2:
            return list(results)

        answer = self._client.generate(prompt=_build_prompt(query, passages), max_tokens=MAX_TOKENS).text
        picked = _parse_ranking(answer, len(passages))
        if not picked:
            raise RuntimeError(f"no ranking in the model's answer: {answer[:200]!r}")

        logger.info("Reranker: ranked %d passages", len(passages))
        rank = {passages[i]: place for place, i in enumerate(picked)}
        # sorted() is stable, so unpicked results keep their order.
        return sorted(results, key=lambda r: rank.get(r.text, len(rank)))

    def check(self) -> None:
        """Raise ``RuntimeError`` if the model is unavailable; generates nothing."""
        self._client.check()


def _build_prompt(query: str, passages: list[str]) -> str:
    body = "\n\n".join(f"[{i}]\n{text[:MAX_PASSAGE_CHARS]}" for i, text in enumerate(passages, 1))
    return (
        f"Search query: {query}\n\n"
        "Rank the passages below by how well each one answers the query. Reply with only a "
        f"JSON array of the {min(PICKS, len(passages))} best passage numbers, best first, "
        f"e.g. [4, 1, 7].\n\n{body}"
    )


def _parse_ranking(answer: str, count: int) -> list[int]:
    """Return the 0-based passage indexes from the last number list in *answer*."""
    lists = re.findall(r"\[[\d,\s]*\]", answer)
    if not lists:
        return []
    numbers = dict.fromkeys(int(n) - 1 for n in re.findall(r"\d+", lists[-1]))
    return [n for n in numbers if 0 <= n < count]


__all__ = ["Reranker"]
