"""Tests for incremental re-ingest (changed/deleted files) and the automatic
sync scheduler. No external services: a fake embedder, a real ChromaDB in
tmp_path."""

from __future__ import annotations

import os
import time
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


def test_unreadable_files_are_not_treated_as_deleted(env, monkeypatch):
    folder, store, _, ingest = env
    ingest()
    # The scan silently misses b.txt although it is still on disk.
    monkeypatch.setattr("ingest.pipeline._scan_folder", lambda *a: [str((folder / "a.txt").resolve())])

    result, _ = ingest()
    assert (result.files_removed, result.chunks_removed) == (0, 0)
    assert set(_documents(store)) == {"a.txt", "b.txt"}


def test_newly_excluded_file_loses_its_chunks(env):
    _, store, _, ingest = env
    ingest()
    result, _ = ingest(excluded_patterns=["b.*"])
    assert result.files_removed == 1
    assert set(_documents(store)) == {"a.txt"}


def test_partly_converted_file_keeps_previous_version(env, monkeypatch):
    folder, store, converter, ingest = env
    ingest()
    _write(folder / "a.txt", "Alpha, edited.", mtime=1_700_002_000)
    partial = ConversionResult(success=True, text="Alpha", format=DocFormat.TXT, metadata={"degraded": "OCR failed"})
    monkeypatch.setattr(converter, "convert", lambda *a, **k: partial)

    result, _ = ingest()
    assert result.files_failed == 1 and result.chunks_removed == 0
    assert _documents(store)["a.txt"] == ["Alpha notes about mangoes."]


def test_failed_ocr_is_not_an_empty_document(tmp_path, monkeypatch):
    import ingest.converter as converter

    monkeypatch.setattr(converter, "_run_pdf_ocr_worker", lambda path: (False, "timed out"))
    monkeypatch.setattr(converter, "_convert_via_markitdown_cli", lambda path: (True, " \n"))
    result = converter.PDFConverter().convert(tmp_path / "scan.pdf")
    assert not result.success and "timed out" in result.error


@pytest.mark.parametrize("interval", [None, 0, ""])
def test_blank_interval_means_startup_only(tmp_path, interval):
    assert SyncScheduler(str(tmp_path / "f.db"), interval)._interval_sec == 0


def _queue_env(tmp_path, monkeypatch):
    """An IngestQueue on its own registry and store, with one registered folder."""
    import web.dependencies as deps
    from types import SimpleNamespace

    folder = tmp_path / "docs"
    folder.mkdir()
    _write(folder / "a.txt", "Alpha notes about mangoes.")
    db = str(tmp_path / "folders.db")
    registry = FolderRegistry(db)
    folder_id = registry.add_folder(FolderConfig(path=str(folder)))
    store, embedder, converter = ChromaStore(persist_directory=str(tmp_path / "c")), FakeEmbedder(), ConverterManager()
    cfg = SimpleNamespace(folders_db_path=db, pipeline_embed_batch_size=50)
    for name, value in {"get_config": cfg, "get_store": store, "get_embedder": embedder, "get_converter": converter}.items():
        monkeypatch.setattr(deps, name, lambda value=value: value)
    return ingest_queue.IngestQueue(), registry, folder_id, str(folder), store, embedder


def test_task_for_a_removed_folder_does_not_recreate_its_collection(tmp_path, monkeypatch):
    queue, registry, folder_id, path, store, embedder = _queue_env(tmp_path, monkeypatch)
    task_id = queue.push_sync(folder_id, path)
    registry.remove_folder(folder_id)

    queue._run_task(task_id)
    assert queue.get_status(task_id)["error"] == "Folder was removed"
    assert store.list_collections() == [] and embedder.texts == []


def test_folder_removed_during_ingest_is_cleaned_up(tmp_path, monkeypatch):
    queue, registry, folder_id, path, store, _ = _queue_env(tmp_path, monkeypatch)
    real_upsert = store.upsert

    def upsert_then_remove(*args):
        registry.remove_folder(folder_id)
        real_upsert(*args)

    monkeypatch.setattr(store, "upsert", upsert_then_remove)
    queue._run_task(queue.push_sync(folder_id, path))
    assert store.list_collections() == []


def test_finished_task_history_is_capped(tmp_path, monkeypatch):
    queue, _, folder_id, path, _, _ = _queue_env(tmp_path, monkeypatch)
    for _ in range(9):
        queue._run_task(queue.push_sync(folder_id, path))
    queue._drop_old_tasks(folder_id)
    assert len(queue.list_all()) == 5


def test_old_task_leaves_a_re_registered_folder_alone(tmp_path, monkeypatch):
    queue, registry, old_id, path, store, _ = _queue_env(tmp_path, monkeypatch)
    old_task = queue.push_sync(old_id, path)
    registry.remove_folder(old_id)
    new_id = registry.add_folder(FolderConfig(path=path))
    queue._run_task(queue.push_sync(new_id, path))

    queue._run_task(old_task)
    assert [c["count"] for c in store.list_collections()] == [1]


def test_re_registering_during_ingest_drops_the_old_chunks(tmp_path, monkeypatch):
    queue, registry, old_id, path, store, _ = _queue_env(tmp_path, monkeypatch)
    real_upsert = store.upsert

    def upsert_then_replace(*args):
        registry.remove_folder(old_id)
        registry.add_folder(FolderConfig(path=path))
        real_upsert(*args)

    monkeypatch.setattr(store, "upsert", upsert_then_replace)
    queue._run_task(queue.push_sync(old_id, path))
    assert store.list_collections() == []


def test_crashed_task_is_not_left_in_the_queue(tmp_path, monkeypatch):
    queue, _, folder_id, path, _, _ = _queue_env(tmp_path, monkeypatch)
    runs = []

    def requeue_then_crash(task_id):
        runs.append(task_id)
        with queue._lock:
            queue._queue.append(task_id)
        raise RuntimeError("database is locked")

    monkeypatch.setattr(queue, "_run_task", requeue_then_crash)
    task_id = queue.push(folder_id, path)
    queue.start()
    time.sleep(0.5)
    queue.stop()
    assert runs == [task_id] and queue._queue == []


def test_worker_survives_a_crashing_task(tmp_path, monkeypatch):
    queue, _, folder_id, path, _, _ = _queue_env(tmp_path, monkeypatch)
    real_run, calls = queue._run_task, []

    def crash_once(task_id):
        calls.append(task_id)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        real_run(task_id)

    monkeypatch.setattr(queue, "_run_task", crash_once)
    first, second = queue.push(folder_id, path), queue.push(folder_id, path)
    queue.start()
    try:
        deadline = time.time() + 20
        while queue.get_status(second)["status"] != "completed" and time.time() < deadline:
            time.sleep(0.05)
    finally:
        queue.stop()
    assert queue.get_status(first)["status"] == "failed"
    assert queue.get_status(second)["status"] == "completed"
