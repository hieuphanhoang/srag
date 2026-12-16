"""SRAG OpenAI-compatible LLM provider.

Talks to any server with an OpenAI-style ``/chat/completions`` endpoint, such
as a local Basalt or llama.cpp server.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from .base import GenerationResult

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
# These servers are often simply not running, so find out fast.
CONNECT_TIMEOUT = 1.0
RETRY_WAIT = 2.0


class OpenAICompatProvider:
    """Text generation through an OpenAI-compatible chat API.

    Parameters
    ----------
    model : str
        Model name as the server lists it.
    base_url : str | None
        API base URL including ``/v1``.
    api_key : str | None
        Sent as a bearer token when set; local servers need none.
    reasoning_effort : str | None
        Sent as ``reasoning_effort`` when set.
    timeout : float
        Longest one :meth:`generate` call may take in seconds, retry included.
    """

    def __init__(
        self,
        model: str | None,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not model:
            raise ValueError("The 'openai' provider needs a model name")
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._timeout = timeout
        url = httpx.URL((base_url or DEFAULT_BASE_URL).rstrip("/") + "/")
        self._client = httpx.Client(
            base_url=url,
            # Requests carry document text: never send them to this machine
            # by way of an HTTP_PROXY.
            trust_env=url.host not in ("127.0.0.1", "localhost", "::1"),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
        )

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs: Any) -> GenerationResult:
        """Generate text from a single prompt.

        ``max_tokens`` includes the model's reasoning. Extra keyword arguments
        go into the request body.

        Raises
        ------
        ValueError
            If *prompt* is empty.
        RuntimeError
            If the server is unreachable, fails, or takes too long.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        body: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            **kwargs,
        }
        if self._reasoning_effort:
            body.setdefault("reasoning_effort", self._reasoning_effort)

        deadline = time.monotonic() + self._timeout
        try:
            resp = self._post(body, deadline)
            # Basalt answers 500 while the machine is briefly short of memory.
            if resp.status_code >= 500 and deadline - time.monotonic() > RETRY_WAIT:
                logger.info("%s answered %d, trying once more", self._model, resp.status_code)
                time.sleep(RETRY_WAIT)
                resp = self._post(body, deadline)
            if resp.is_error:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json()
            text = data["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            raise RuntimeError(f"{self._model} at {self._client.base_url}: {exc or type(exc).__name__}") from exc
        return GenerationResult(text=text, model=self._model, usage=data.get("usage"))

    def _post(self, body: dict[str, Any], deadline: float) -> httpx.Response:
        remaining = max(deadline - time.monotonic(), 0.1)
        return self._client.post(
            "chat/completions", json=body, timeout=httpx.Timeout(remaining, connect=CONNECT_TIMEOUT)
        )

    def generate_batch(
        self, prompts: list[str], max_tokens: int = 512, **kwargs: Any
    ) -> list[GenerationResult]:
        """Generate text for several prompts; a failed one gives an empty text."""
        results = []
        for i, prompt in enumerate(prompts):
            try:
                results.append(self.generate(prompt, max_tokens=max_tokens, **kwargs))
            except Exception as exc:
                logger.error("Batch generate failed for prompt %d: %s", i, exc)
                results.append(GenerationResult(text="", model=self._model))
        return results

    def check(self) -> None:
        """Raise ``RuntimeError`` unless the server is up and has this model."""
        try:
            resp = self._client.get("models", timeout=httpx.Timeout(5.0, connect=CONNECT_TIMEOUT))
            resp.raise_for_status()
            names = [m["id"] for m in resp.json()["data"]]
        except Exception as exc:
            raise RuntimeError(f"No answer from {self._client.base_url}: {exc or type(exc).__name__}") from exc
        if self._model not in names:
            raise RuntimeError(f"{self._client.base_url} does not serve {self._model!r}, only {names}")

    @property
    def model_name(self) -> str:
        return self._model

    def __repr__(self) -> str:  # noqa: D105
        return f"OpenAICompatProvider(model={self._model!r})"
