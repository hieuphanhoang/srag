"""The search shared by the web API and the MCP server (web.dependencies.run_search)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import web.dependencies as deps
import web.routes as routes
from core.config import Config
from ingest.folder_registry import FolderConfig, FolderRegistry, collection_name_for_path
from mcp_server import tools as mcp_tools
from mcp_server.server import srag_search
from store.chromadb_store import ChromaStore


class FakeReranker:
    """Reverses the results, or fails."""

    def __init__(self) -> None:
        self.seen: list[int] = []
        self.error: Exception | None = None

    def rerank(self, query, results):
        self.seen.append(len(results))
        if self.error:
            raise self.error
        return results[::-1]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """60 chunks in folder a and one in folder b; chunk 0 is the closest."""
    cfg = Config()
    store = ChromaStore(str(tmp_path / "db"))
    registry = FolderRegistry(str(tmp_path / "folders.db"))
    names, ids = {}, {}
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        path = str((tmp_path / folder).resolve())
        ids[folder] = registry.add_folder(FolderConfig(path=path))
        names[folder] = collection_name_for_path(path)

    def add(folder, texts, vectors):
        store.upsert(names[folder], {
            "ids": texts, "documents": texts, "embeddings": vectors,
            "metadatas": [{"filename": f"{folder}.txt", "chunk_index": i} for i in range(len(texts))],
        })

    add("a", [f"a{i}" for i in range(60)], [[1.0, 0.01 * i] for i in range(60)])
    add("b", ["b0"], [[-0.1, 1.0]])
    reranker = FakeReranker()
    embedded: list[str] = []

    def embed_query(q):
        embedded.append(q)
        return [1.0, 0.0]

    monkeypatch.setattr(deps, "get_config", lambda: cfg)
    monkeypatch.setattr(deps, "get_store", lambda: store)
    monkeypatch.setattr(deps, "get_registry", lambda: registry)
    monkeypatch.setattr(routes, "get_registry", lambda: registry)
    monkeypatch.setattr(deps, "get_embedder", lambda: SimpleNamespace(embed_query=embed_query))
    monkeypatch.setattr(deps, "_reranker_cache", {"reranker": reranker})
    yield SimpleNamespace(cfg=cfg, registry=registry, ids=ids, reranker=reranker, embedded=embedded)
    registry.close()


def _texts(outcome) -> list[str]:
    return [r.text for r in outcome.results]


def test_reranker_gets_every_retrieved_candidate(env):
    """Regression: it used to get top_k * 2 and then skip itself."""
    outcome = deps.run_search("q", top_k=3, rerank=True)
    assert env.reranker.seen == [50]
    assert _texts(outcome) == ["a49", "a48", "a47"]
    assert outcome.reranked and outcome.rerank_error is None


def test_large_top_k_is_filled(env):
    assert len(deps.run_search("q", top_k=55).results) == 55
    assert _texts(deps.run_search("q", top_k=100, rerank=False))[-1] == "b0"  # no minimum score unless asked


def test_failed_rerank_keeps_vector_order(env):
    env.reranker.error = RuntimeError("server down")
    outcome = deps.run_search("q", top_k=3, rerank=True)
    assert _texts(outcome) == ["a0", "a1", "a2"]
    assert not outcome.reranked and "server down" in outcome.rerank_error


def test_unusable_rerank_model_keeps_vector_order(env, monkeypatch):
    monkeypatch.setattr(deps, "_reranker_cache", {})
    env.cfg.llm_rerank = "no-such-provider/m"
    outcome = deps.run_search("q", top_k=3, rerank=True)
    assert _texts(outcome) == ["a0", "a1", "a2"]
    assert not outcome.reranked and "no-such-provider" in outcome.rerank_error


def test_rerank_setting_is_the_default_and_the_off_switch(env):
    assert deps.run_search("q").reranked
    assert not deps.run_search("q", rerank=False).reranked
    env.cfg.search_rerank_enabled = False
    assert deps.run_search("q").rerank_error is None
    outcome = deps.run_search("q", rerank=True)
    assert not outcome.reranked and "turned off" in outcome.rerank_error
    assert len(env.reranker.seen) == 1


def test_final_k_is_the_default_count(env):
    env.cfg.search_final_k = 4
    assert len(deps.run_search("q").results) == 4


def test_rewritten_queries_are_embedded_once(env):
    deps._reranker_cache["rewriter"] = SimpleNamespace(rewrite=lambda q: [q, "v", "v"])
    outcome = deps.run_search("q", top_k=3, rewrite=True, rerank=False)
    assert env.embedded == ["q", "v"]
    assert outcome.rewritten_query == "v"
    assert _texts(outcome) == ["a0", "a1", "a2"]


def test_mcp_search_reranks_by_default_and_drops_far_chunks(env):
    results = srag_search("q", top_k=100)
    assert env.reranker.seen == [60]  # b0 is below min_score
    assert [r["content"] for r in results[:2]] == ["a59", "a58"]
    assert all(r["reranked"] for r in results)
    assert not srag_search("q", rerank_results=False)[0]["reranked"]


def test_mcp_search_respects_excluded_folders(env):
    env.registry.update_folder_metadata(env.ids["a"], excluded=True)
    assert srag_search("q") == []
    env.registry.update_folder_metadata(env.ids["a"], single_search=True)  # excluded still wins
    assert srag_search("q") == []


def test_a_chunk_keeps_its_best_distance_over_all_query_variants(env, monkeypatch):
    """Otherwise min_score drops a chunk that only the rewritten query matches."""
    deps._reranker_cache["rewriter"] = SimpleNamespace(rewrite=lambda q: [q, "v"])
    vectors = {"q": [1.0, 0.0], "v": [-0.1, 1.0]}
    monkeypatch.setattr(deps, "get_embedder", lambda: SimpleNamespace(embed_query=vectors.get))
    results = srag_search("q", top_k=100, rewrite_query=True, rerank_results=False)
    scores = {r["content"]: r["score"] for r in results}
    assert scores["b0"] == pytest.approx(0, abs=1e-5)


def test_copies_of_one_chunk_are_not_reported_as_reranked(env, monkeypatch):
    chunk = deps.SearchResult(text="same", metadata={}, distance=0.1, collection="x")
    store = SimpleNamespace(multi_collection_search=lambda **kw: [chunk, deps.SearchResult("same", {}, 0.1, "y")])
    monkeypatch.setattr(deps, "get_store", lambda: store)
    outcome = deps.run_search("q", rerank=True)
    assert len(outcome.results) == 2 and not outcome.reranked


@pytest.mark.parametrize("update, status", [
    ({"search_final_k": 5}, 200), ({"search_final_k": None}, 422), ({"search_final_k": 0}, 422), ({"search_final_k": True}, 422), ({"nope": 1}, 400),
])
def test_config_patch_is_validated(env, monkeypatch, update, status):
    monkeypatch.setattr(routes, "get_config", lambda: env.cfg)
    app = FastAPI()
    routes.register_routes(app)
    assert TestClient(app).patch("/api/config", json=update).status_code == status
    assert env.cfg.search_final_k == (5 if status == 200 else 10)


def test_web_search_reports_whether_it_reranked(env):
    app = FastAPI()
    routes.register_routes(app)
    client = TestClient(app)
    data = client.post("/api/search", json={"query": "q", "top_k": 2}).json()
    assert data["reranked"] is True and data["rerank_error"] is None
    assert [r["text"] for r in data["results"]] == ["a49", "a48"]

    env.reranker.error = RuntimeError("server down")
    data = client.post("/api/search", json={"query": "q", "top_k": 2}).json()
    assert data["reranked"] is False and "server down" in data["rerank_error"]
    assert [r["text"] for r in data["results"]] == ["a0", "a1"]


@pytest.mark.parametrize("enabled, error, expected", [
    (True, None, "ok"), (True, RuntimeError("No answer"), "error"), (False, RuntimeError("unused"), "off"),
])
def test_mcp_health_reports_the_rerank_model(monkeypatch, tmp_path, enabled, error, expected):
    def check():
        if error:
            raise error

    cfg = Config(chromadb_path=str(tmp_path), search_rerank_enabled=enabled)
    monkeypatch.setattr(mcp_tools, "load_config", lambda: cfg)
    monkeypatch.setattr(deps, "get_config", lambda: cfg)
    monkeypatch.setattr(mcp_tools, "get_embedder", lambda: SimpleNamespace(dimension=2))
    monkeypatch.setattr(deps, "_reranker_cache", {"reranker": SimpleNamespace(check=check)})
    health = mcp_tools.SragTools.health_check()
    assert health["components"]["rerank"]["status"] == expected
    assert health["status"] == ("degraded" if expected == "error" else "healthy")


def test_first_call_to_get_registry_does_not_hang(tmp_path):
    """Regression: it took the same lock again inside get_config()."""
    (tmp_path / "config.yaml").write_text("folders_db_path: folders.db\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, "-c", "from web.dependencies import get_registry; get_registry().close()"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(Path(deps.__file__).parents[1])}, check=True, timeout=60,
    )


def test_config_warnings_stay_off_stdout(tmp_path, capsys):
    """stdout carries the MCP protocol."""
    from core.config import load_config

    path = tmp_path / "c.yaml"
    path.write_text("nonsense: 1\nopenai:\n  base_url: http://x/v1\n", encoding="utf-8")
    assert load_config(str(path)).openai_base_url == "http://x/v1"
    load_config(str(tmp_path / "missing.yaml"))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "nonsense" in captured.err and "not found" in captured.err
