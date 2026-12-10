"""Background threads: everything slow (ffmpeg, the vision model) runs here, never on the GUI thread."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Callable, Iterable

from PySide6.QtCore import QThread, Signal

from .. import pipeline
from ..lmstudio import LMStudio, LMStudioError, LoadFailed, ModelEntry, ServerDown, VisionSession
from ..media import CancelToken, Cancelled, MediaError
from ..project import Clip, Project, Source


class ProbeWorker(QThread):
    """Reads media info and makes a thumbnail for newly added videos."""

    probed = Signal(str)

    def __init__(self, project: Project, source_ids: list[str]) -> None:
        super().__init__()
        self.project = project
        self.source_ids = list(source_ids)
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        def one(source_id: str) -> None:
            if self._stop:
                return
            source = self.project.sources.get(source_id)
            if source is None:
                return
            try:
                pipeline.probe_source(self.project, source)
            except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop the rest
                source.info, source.error = None, str(exc)
            self.probed.emit(source_id)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, self.source_ids))
        if not self._stop:
            self.project.save()


class ModelsWorker(QThread):
    """Lists the models in the LM Studio folder and asks the server which are loaded."""

    ready = Signal(list, bool)

    def __init__(self, base_url: str, models_dir: str) -> None:
        super().__init__()
        self.client = LMStudio(base_url, models_dir)

    def run(self) -> None:
        try:
            server = self.client.server_ok()
            entries = self.client.list_models()
        except Exception:  # noqa: BLE001 - an empty list is the visible outcome
            server, entries = False, []
        self.ready.emit(entries, server)


class _Forward(pipeline.Events):
    def __init__(self, worker: "ScanWorker") -> None:
        self.worker = worker

    def log(self, message: str) -> None:
        self.worker.log.emit(message)

    def stage(self, source_id: str, text: str, fraction: float) -> None:
        self.worker.stage.emit(source_id, text, float(fraction))

    def clip_added(self, clip: Clip) -> None:
        self.worker.clipAdded.emit(clip.file)

    def source_changed(self, source_id: str) -> None:
        self.worker.sourceChanged.emit(source_id)


class ScanWorker(QThread):
    """Runs find-and-trim over a list of source videos, one after another."""

    log = Signal(str)
    stage = Signal(str, str, float)
    clipAdded = Signal(str)
    sourceChanged = Signal(str)
    sourceStarted = Signal(str)
    sourceFinished = Signal(str, str)
    done = Signal(str, bool)

    def __init__(
        self,
        project: Project,
        source_ids: list[str],
        client: LMStudio,
        entry: ModelEntry,
        options: pipeline.ScanOptions,
        unload_after: bool,
        redo: Iterable[str] = (),
    ) -> None:
        super().__init__()
        self.project = project
        self.source_ids = list(source_ids)
        # Videos whose earlier search with these settings never finished: their half-made set of
        # clips is replaced, whatever was chosen for the others.
        self.redo = set(redo)
        self.client = client
        self.entry = entry
        self.options = options
        self.unload_after = unload_after
        self.cancel = CancelToken()

    def stop(self) -> None:
        self.cancel.cancel()

    def _scan(self, source: Source, session: VisionSession, events: pipeline.Events) -> pipeline.ScanResult:
        options = replace(self.options, replace_existing=True) if source.id in self.redo else self.options
        try:
            return pipeline.scan_source(self.project, source, session, options, self.cancel, events)
        except ServerDown:
            # Nobody is watching a long run: bring LM Studio's server back once before giving up.
            self.cancel.check()
            self.log.emit("LM Studio's server stopped answering; starting it again.")
            self.client.ensure_server()
            return pipeline.scan_source(self.project, source, session, options, self.cancel, events)

    def run(self) -> None:
        events = _Forward(self)
        session = VisionSession(self.client, self.entry, self.log.emit)
        scenes = clips = failed = 0
        summary, ok = "", True
        try:
            self.project.reconcile()  # clips deleted in the file manager must not count as existing
            self.client.ensure_server()  # fail now, not after minutes of analysis; the model loads on first use
            for source_id in self.source_ids:
                self.cancel.check()
                source = self.project.sources.get(source_id)
                if source is None:
                    continue
                # Probe again: the file may have been replaced since it was added.
                pipeline.probe_source(self.project, source)
                self.sourceStarted.emit(source_id)
                self.log.emit(f"{source.name}: searching for “{self.options.description}”.")
                try:
                    result = self._scan(source, session, events)
                except (Cancelled, ServerDown, LoadFailed):
                    raise
                except (MediaError, LMStudioError, OSError) as exc:
                    failed += 1
                    # Kept in the record so it is still there to read when the user comes back;
                    # not marked complete, so the next run tries this video again.
                    source.scanned = {**source.scanned, "complete": False, "failed": True, "note": f"Failed: {exc}"}
                    self.log.emit(f"{source.name}: failed. {exc}")
                    self.sourceFinished.emit(source_id, f"Failed: {exc}")
                    continue
                scenes += result.scenes
                clips += result.clips
                self.sourceFinished.emit(source_id, result.note)
            summary = f"Done: {clips} clip(s) from {scenes} scene(s) in {len(self.source_ids)} video(s)"
            if failed:
                summary += f"; {failed} video(s) failed"
            summary += "."
        except Cancelled:
            summary = f"Stopped. {clips} clip(s) were cut before stopping."
        except Exception as exc:  # noqa: BLE001 - report anything unexpected instead of dying silently
            summary, ok = f"Stopped: {exc}", False
        finally:
            try:
                self.project.save()
            except OSError:
                pass
            try:
                session.close(unload=self.unload_after)
            except Exception:  # noqa: BLE001
                pass
        self.done.emit(summary, ok)


class JobWorker(QThread):
    """Runs one callable off the GUI thread. The callable receives this worker (for cancel/progress)."""

    succeeded = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, job: Callable[["JobWorker"], object]) -> None:
        super().__init__()
        self.job = job
        self.cancel = CancelToken()

    def stop(self) -> None:
        self.cancel.cancel()

    def run(self) -> None:
        try:
            result = self.job(self)
        except Cancelled:
            self.failed.emit("Stopped.")
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.succeeded.emit(result)
