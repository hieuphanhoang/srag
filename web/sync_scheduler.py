"""SRAG Sync Scheduler — keeps registered folders in step with what's on disk.

Driven by config.yaml's ``sync`` section: when ``auto_start`` is true, every
registered folder gets a ``sync`` task as soon as the server starts, and again
every ``interval_minutes`` (0 = startup only). A sync only re-processes files
changed since they were last indexed and removes chunks of deleted files, so
a pass over an unchanged folder is cheap.

Runs only inside the web app (started from its lifespan) — the MCP server is a
separate process and must not sync the same database concurrently.
"""

from __future__ import annotations

import logging
import threading

from ingest.folder_registry import FolderRegistry

logger = logging.getLogger(__name__)


class SyncScheduler:
    """Background thread that queues a sync for every registered folder."""

    def __init__(self, folders_db_path: str, interval_minutes: float | None) -> None:
        self._folders_db_path = folders_db_path
        self._interval_sec = max(0.0, float(interval_minutes or 0)) * 60
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="sync-scheduler", daemon=True)
        self._thread.start()
        if self._interval_sec:
            logger.info("SyncScheduler started (every %.0f min).", self._interval_sec / 60)
        else:
            logger.info("SyncScheduler started (startup sync only).")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        logger.info("SyncScheduler stopped.")

    def sync_all(self) -> list[str]:
        """Queue a sync for every registered folder. Returns the task IDs."""
        from web.ingest_queue import get_ingest_queue

        registry = FolderRegistry(self._folders_db_path)
        try:
            folders = registry.list_folders()
        finally:
            registry.close()

        queue = get_ingest_queue()
        task_ids = [queue.push_sync(folder["id"], folder["path"]) for folder in folders]
        if folders:
            logger.info("Queued sync for %d registered folder(s).", len(folders))
        return task_ids

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.sync_all()
            except Exception:
                logger.exception("Scheduled sync failed to queue.")
            if not self._interval_sec or self._stop_event.wait(self._interval_sec):
                return


__all__ = ["SyncScheduler"]
