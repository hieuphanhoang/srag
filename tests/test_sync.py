"""Tests for incremental re-ingest (changed/deleted files) and the automatic
sync scheduler. No external services: a fake embedder, a real ChromaDB in
tmp_path."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import web.ingest_queue as ingest_queue
from ingest.converter import ConversionResult, ConverterManager, DocFormat
from ingest.folder_registry import FolderConfig, FolderRegistry
from ingest.pipeline import run
from store.chromadb_store import ChromaStore
from web.sync_scheduler import SyncScheduler

COLLECTION = "docs"


class FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [[float(len(t)), 1.0, 0.0] for t in texts]


class FlakyConverter(ConverterManager):
    """Real converters, except files named in ``fail`` report a conversion failure."""

    def __init__(self) -> None:
        super().__init__()
        self.fail: set[str] = set()

    def convert(self, file_path, *args, **kwargs):
        if Path(file_path).name in self.fail:
            return ConversionResult(success=False, error="boom", format=DocFormat.TXT)
        return super().convert(file_path, *args, **kwargs)


def _write(path: Path, text: str, mtime: int | None = None) -> None:
    path.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _documents(store: ChromaStore) -> dict[str, list[str]]:
    data = store.get_or_create_collection(COLLECTION).get(include=["documents", "metadatas"])
    by_file: dict[str, list[str]] = {}
    for doc, meta in zip(data["documents"], data["metadatas"]):
        by_file.setdefault(meta["filename"], []).append(doc)
    return by_file


@pytest.fixture
def env(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    _write(folder / "a.txt", "Alpha notes about mangoes.", mtime=1_700_000_000)
    _write(folder / "b.txt", "Beta notes about rivers.", mtime=1_700_000_000)
    store = ChromaStore(persist_directory=str(tmp_path / "chroma"))
    converter = FlakyConverter()

    def ingest(**kwargs):
        embedder = FakeEmbedder()
        result = run(str(folder), converter, embedder, store, COLLECTION, **kwargs)
        return result, embedder

    return folder, store, converter, ingest


def test_unchanged_files_are_skipped(env):
    _, store, _, ingest = env
    first, _ = ingest()
    assert first.files_processed == 2

    second, embedder = ingest()
    assert (second.files_processed, second.files_skipped, second.chunks_removed) == (0, 2, 0)
    assert embedder.texts == []
    assert set(_documents(store)) == {"a.txt", "b.txt"}


def test_changed_file_replaces_its_old_chunks(env):
    folder, store, _, ingest = env
    ingest()
    _write(folder / "a.txt", "Alpha notes, now about volcanoes instead.", mtime=1_700_000_500)

    result, embedder = ingest()
    assert (result.files_processed, result.files_skipped) == (1, 1)
    assert result.chunks_removed == 1
    assert _documents(store)["a.txt"] == ["Alpha notes, now about volcanoes instead."]
    assert all("volcanoes" in t for t in embedder.texts)


def test_deleted_file_chunks_are_removed(env):
    folder, store, _, ingest = env
    ingest()
    (folder / "b.txt").unlink()

    result, _ = ingest()
    assert (result.files_removed, result.chunks_removed) == (1, 1)
    assert set(_documents(store)) == {"a.txt"}


def test_failed_conversion_keeps_previous_chunks(env):
    folder, store, converter, ingest = env
    ingest()
    _write(folder / "a.txt", "Alpha, edited.", mtime=1_700_000_900)
    converter.fail.add("a.txt")

    result, _ = ingest()
    assert result.files_failed == 1 and result.chunks_removed == 0
    assert _documents(store)["a.txt"] == ["Alpha notes about mangoes."]

    converter.fail.clear()
    retry, _ = ingest()
    assert retry.files_processed == 1
    assert _documents(store)["a.txt"] == ["Alpha, edited."]


def test_file_emptied_of_text_loses_its_chunks(env):
    folder, store, _, ingest = env
    ingest()
    _write(folder / "a.txt", "   ", mtime=1_700_001_000)

    result, _ = ingest()
    assert result.chunks_removed == 1
    assert "a.txt" not in _documents(store)


def test_chunks_without_file_signature_are_rebuilt(env):
    folder, store, _, ingest = env
    source = str((folder / "a.txt").resolve())
    store.upsert(COLLECTION, {
        "ids": ["legacy-a"],
        "documents": ["old text from before mtime tracking"],
        "embeddings": [[1.0, 1.0, 0.0]],
        "metadatas": [{"filename": "a.txt", "source": source, "chunk_index": 0, "total_chunks": 1}],
    })

    result, _ = ingest()
    assert result.files_processed == 2 and result.chunks_removed == 1
    assert _documents(store)["a.txt"] == ["Alpha notes about mangoes."]


def test_force_reprocesses_unchanged_files(env):
    _, _, _, ingest = env
    ingest()
    result, _ = ingest(force=True)
    assert (result.files_processed, result.files_skipped, result.chunks_removed) == (2, 0, 0)


def test_missing_folder_fails_and_keeps_index(env, tmp_path):
    folder, store, converter, ingest = env
    ingest()
    folder.rename(tmp_path / "unplugged")

    with pytest.raises(FileNotFoundError):
        ingest()
    assert set(_documents(store)) == {"a.txt", "b.txt"}


def test_scheduler_queues_each_folder_once(tmp_path, monkeypatch):
    queue = ingest_queue.IngestQueue()  # worker not started: tasks stay pending
    monkeypatch.setattr(ingest_queue, "_queue_instance", queue)
    db = tmp_path / "folders.db"
    registry = FolderRegistry(db)
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        registry.add_folder(FolderConfig(path=str(tmp_path / name)))
    registry.close()

    scheduler = SyncScheduler(str(db), interval_minutes=30)
    first = scheduler.sync_all()
    again = scheduler.sync_all()

    assert len(first) == 2 and again == first
    assert [t["kind"] for t in queue.list_all()] == ["sync", "sync"]
