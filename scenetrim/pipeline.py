"""The work the app does to one source video, free of any GUI code.

``scan_source`` runs the whole chain: analyse (shot cuts + loudness), ask the vision model which
stretches match the description, lay clip windows inside them, export, check and caption.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import detect, h3rules, media, trim
from .lmstudio import Verdict, VisionSession
from .media import CancelToken, Cancelled, MediaError, VideoInfo
from .project import Clip, Project, Source

FRAME_EDGE = 640  # long edge of the frames shown to the model when searching
CAPTION_EDGE = 768
VISION_WORKERS = 4  # LM Studio loads models with four parallel slots
EXPORT_WORKERS = 3
# Clip thumbnails show the middle of the trained frames; the first frame is often mid-fade.
CLIP_THUMB_AT = (h3rules.TRAIN_FRAMES // 2) / h3rules.FPS


@dataclass
class ScanOptions:
    description: str
    interval: float = 1.0
    min_confidence: int = 70
    max_per_scene: int = 0
    gap: float = 0.0
    silence_db: float = -60.0
    caption_mode: str = "description"  # "description" or "ai"
    caption_prefix: str = ""
    replace_existing: bool = True

    @classmethod
    def from_settings(cls, settings: dict, replace_existing: bool = True) -> "ScanOptions":
        return cls(
            description=str(settings.get("description") or "").strip(),
            interval=float(settings.get("interval") or 1.0),
            min_confidence=int(settings.get("min_confidence") or 0),
            max_per_scene=int(settings.get("max_per_scene") or 0),
            gap=float(settings.get("gap") or 0.0),
            silence_db=float(settings.get("silence_db") or -60.0),
            caption_mode=str(settings.get("caption_mode") or "description"),
            caption_prefix=str(settings.get("caption_prefix") or ""),
            replace_existing=replace_existing,
        )


class Events:
    """Callbacks from the pipeline; the GUI overrides them, the defaults do nothing."""

    def log(self, message: str) -> None: ...

    def stage(self, source_id: str, text: str, fraction: float) -> None: ...

    def clip_added(self, clip: Clip) -> None: ...

    def source_changed(self, source_id: str) -> None: ...


def search_key(options: ScanOptions, model: str, canvas: tuple[int, int]) -> dict:
    """Everything that decides which clips a search produces. Two searches with the same key over
    the same file give the same result, which is what lets a stopped batch carry on."""
    return {
        "description": options.description,
        "model": model,
        "interval": float(options.interval),
        "min_confidence": int(options.min_confidence),
        "max_per_scene": int(options.max_per_scene),
        "gap": float(options.gap),
        "silence_db": float(options.silence_db),
        "caption_mode": options.caption_mode,
        "caption_prefix": options.caption_prefix,
        "canvas": [int(canvas[0]), int(canvas[1])],
    }


def search_state(source: Source, key: dict) -> str:
    """How far this exact search got on a video: "done", "partial" (started, never finished) or ""."""
    record = source.scanned
    if not record or source.info is None or record.get("key") != key or record.get("stamp") != source.info.stamp:
        return ""
    return "done" if record.get("complete") else "partial"


@dataclass
class ScanResult:
    scenes: int = 0
    clips: int = 0
    rejected: int = 0
    note: str = ""


class _VerdictCache:
    """Answers the model already gave for this video, description, model and frame size."""

    def __init__(self, path: Path, key: dict) -> None:
        self.path = path
        self.key = key
        self.lock = threading.Lock()
        self.items: dict[str, list] = {}
        self.dirty = False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("key") == key:
                self.items = dict(data.get("verdicts") or {})
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
            pass

    def get(self, t: float) -> Optional[Verdict]:
        with self.lock:
            item = self.items.get(str(int(round(t * 1000))))
        if not item:
            return None
        return Verdict(bool(item[0]), int(item[1]), str(item[2]))

    def put(self, t: float, verdict: Verdict) -> None:
        with self.lock:
            self.items[str(int(round(t * 1000)))] = [verdict.match, verdict.confidence, verdict.seen]
            self.dirty = True

    def save(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(self.path.name + ".tmp")
            temp.write_text(json.dumps({"key": self.key, "verdicts": self.items}), encoding="utf-8")
            os.replace(temp, self.path)
            self.dirty = False


def fmt_time(seconds: float) -> str:
    seconds = round(max(0.0, seconds), 2)  # round first, so 59.999 never prints as "60.00"
    minutes, rest = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}:{minutes:02d}:{rest:05.2f}" if hours else f"{minutes:02d}:{rest:05.2f}"


def probe_source(project: Project, source: Source) -> None:
    """Fill in the source's media info and thumbnail."""
    try:
        source.info = media.probe(source.path)
        source.error = ""
    except MediaError as exc:
        source.info, source.error = None, str(exc)
        return
    thumb = project.source_thumb(source.id)
    if not thumb.is_file():
        media.write_thumbnail(source.path, thumb, t=min(source.info.duration * 0.1, 30.0), representative=True)


def analyse_source(
    project: Project,
    source: Source,
    cancel: Optional[CancelToken] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> tuple[list[float], np.ndarray]:
    """Shot cuts and loudness envelope, computed once per file and cached."""
    info = source.info
    if info is None:
        raise MediaError(source.error or "the video could not be read")
    envelope = project.load_envelope(source)
    cuts = source.cuts if source.cuts is not None and source.cuts_stamp == info.stamp else None
    results: dict[str, object] = {}

    def run_envelope() -> None:
        try:
            results["envelope"] = media.audio_envelope(info, cancel)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
            results["envelope_error"] = exc

    worker = None
    if envelope is None:
        worker = threading.Thread(target=run_envelope, daemon=True)
        worker.start()
    try:
        if cuts is None:
            cuts = media.detect_cuts(info, cancel, progress)
            source.cuts, source.cuts_stamp = cuts, info.stamp
    finally:
        if worker is not None:
            worker.join()
    if envelope is None:
        if "envelope_error" in results:
            raise results["envelope_error"]  # type: ignore[misc]
        envelope = results["envelope"]  # type: ignore[assignment]
        project.store_envelope(source, envelope)
    if progress is not None:
        progress(1.0)
    return cuts, envelope


def _clip_info(path: Path, canvas: tuple[int, int]) -> VideoInfo:
    return VideoInfo(
        path=str(path), duration=h3rules.EXPORT_SECONDS, width=canvas[0], height=canvas[1],
        fps=float(h3rules.FPS), has_audio=True,
    )  # fmt: skip


def ai_caption(session: VisionSession, clip_path: Path, canvas: tuple[int, int], description: str,
               cancel: Optional[CancelToken] = None) -> str:  # fmt: skip
    """Ask the vision model to describe a finished clip from its first, middle and last frames."""
    info = _clip_info(clip_path, canvas)
    size = media.preview_size(canvas, CAPTION_EDGE)
    last = (h3rules.TRAIN_FRAMES - 1) / h3rules.FPS
    frames = [media.grab_frame(info, t, size, cancel) for t in (0.0, last / 2, last)]
    frames = [frame for frame in frames if frame]
    if not frames:
        return ""
    return session.caption(frames, description)


def _finish_clip(
    project: Project,
    source: Source,
    window: trim.Window,
    canvas: tuple[int, int],
    options: ScanOptions,
    session: Optional[VisionSession],
    origin: str,
    confidence: int,
    cancel: Optional[CancelToken],
) -> tuple[Optional[Clip], str]:
    """Export one window, check it as the trainer would, caption it. Returns (clip, '') or (None, why)."""
    info = source.info
    assert info is not None
    dest = project.clip_path(trim.clip_filename(source.id, window.start))
    trim.export_clip(info, window.start, dest, canvas, cancel=cancel)
    report = h3rules.check_clip(dest)
    if not report.ok:
        for leftover in (dest, trim.caption_path(dest)):
            try:
                leftover.unlink()
            except OSError:
                pass
        return None, report.summary()
    text = options.description
    if options.caption_mode == "ai" and session is not None:
        try:
            text = ai_caption(session, dest, canvas, options.description, cancel) or options.description
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001 - a failed caption falls back to the description
            text = options.description
    caption = trim.build_caption(options.caption_prefix, text)
    trim.write_caption(dest, caption)
    media.write_thumbnail(dest, project.clip_thumb(dest.name), t=CLIP_THUMB_AT, width=320)
    clip = Clip(
        file=dest.name,
        source_id=source.id,
        start=window.start,
        length=window.length,
        label=options.description,
        caption=caption,
        origin=origin,
        ok=True,
        check=report.summary(),
        peak_db=report.peak_db,
        confidence=confidence,
    )
    project.add_clip(clip)
    return clip, ""


def scan_source(
    project: Project,
    source: Source,
    session: VisionSession,
    options: ScanOptions,
    cancel: CancelToken,
    events: Optional[Events] = None,
) -> ScanResult:
    """Find the described scene in one video and cut every usable clip from it."""
    events = events or Events()
    result = ScanResult()
    info = source.info
    if info is None:
        result.note = source.error or "could not be read"
        return result
    reason = info.unusable_reason()
    if reason:
        result.note = reason
        events.log(f"{source.name}: skipped. {reason}.")
        return result
    canvas = project.canvas
    length = trim.source_seconds(info)
    threshold = max(h3rules.SILENT_PEAK, h3rules.db_to_peak(options.silence_db))

    # Record that this search began, on disk, so a run that is stopped, crashes or loses power is
    # recognised as unfinished the next time and taken up again.
    key = search_key(options, session.entry.rel_path, canvas)

    def record(checked: int, matched: int, note: str, complete: bool) -> dict:
        return {
            "key": key,
            "stamp": info.stamp,
            "complete": complete,
            "description": options.description,
            "model": session.entry.name,
            "frames_checked": checked,
            "frames_matched": matched,
            "note": note,
            "when": time.strftime("%Y-%m-%d %H:%M"),
        }

    source.scanned = record(0, 0, "", False)
    project.save()

    # 1. Shot cuts and loudness.
    events.stage(source.id, "Reading shots and sound", 0.0)
    cuts, envelope = analyse_source(
        project, source, cancel, lambda f: events.stage(source.id, "Reading shots and sound", f * 0.1)
    )
    cancel.check()
    events.source_changed(source.id)  # the shot cuts are known now: let the timeline show them

    def has_sound(start: float, end: float) -> bool:
        lo, hi = int(start * media.ENVELOPE_RATE), int(np.ceil(end * media.ENVELOPE_RATE))
        return lo < len(envelope) and float(envelope[lo:hi].max(initial=0.0)) > threshold

    if not has_sound(0.0, info.duration):
        result.note = "Silent soundtrack, cannot be used"
        events.log(f"{source.name}: skipped. Its soundtrack is silent throughout, and Unsloth refuses silent clips.")
        source.scenes = []
        source.scanned = record(0, 0, result.note, True)
        project.save()
        return result

    # 2. Ask the model.
    frame_size = media.preview_size(canvas, FRAME_EDGE)
    cache = _VerdictCache(
        project.verdicts_path(source.id),
        {"stamp": info.stamp, "model": session.entry.rel_path, "description": options.description,
         "size": list(frame_size)},  # fmt: skip
    )

    def classify(t: float) -> Verdict:
        cached = cache.get(t)
        if cached is not None:
            return cached
        if not has_sound(max(0.0, t - length), t + length):
            return Verdict(False, 100, "no sound here")  # no clip could be cut around this frame
        frame = media.grab_frame(info, t, frame_size, cancel)
        if frame is None:
            return Verdict(False, 0, "no frame decoded")
        verdict = session.classify(frame, options.description)
        cache.put(t, verdict)
        return verdict

    def on_sample(t: float, verdict: Verdict, hit: bool) -> None:
        if hit:
            events.log(f"{fmt_time(t)} ✓ {verdict.confidence}% {verdict.seen}")

    reached = 0.1

    def on_progress(done: int, total: int) -> None:
        # Edge refinement adds frames to the total as it goes; never let the bar run backwards.
        nonlocal reached
        reached = max(reached, 0.1 + 0.6 * done / max(1, total))
        events.stage(source.id, f"Checking frames {done}/{total}", reached)

    events.stage(source.id, "Checking frames", 0.1)
    try:
        scenes, stats = detect.find_scenes(
            info,
            cuts,
            classify,
            interval=options.interval,
            min_confidence=options.min_confidence,
            min_length=length,
            workers=VISION_WORKERS,
            cancel=cancel,
            progress=on_progress,
            on_sample=on_sample,
        )
    finally:
        cache.save()
    cancel.check()
    source.scenes = scenes
    result.scenes = len(scenes)

    # 3. Lay clip windows inside the scenes.
    kept: list[tuple[float, float]] = []
    if options.replace_existing:
        for clip in project.clips_of(source.id):
            if clip.origin == "auto":
                project.delete_clip(clip)
            else:
                kept.append((clip.start, clip.length))
    else:
        kept = [(clip.start, clip.length) for clip in project.clips_of(source.id)]
    plan = trim.plan_windows(
        info,
        [(scene.start, scene.end) for scene in scenes],
        envelope,
        silence_db=options.silence_db,
        max_per_scene=options.max_per_scene,
        gap=options.gap,
        existing=kept,
    )
    events.source_changed(source.id)
    events.log(
        f"{source.name}: {stats.frames_checked} frames checked, {stats.frames_matched} matched, "
        f"{len(scenes)} scene(s), {len(plan.windows)} clip(s) to cut"
        + (f" (skipped: {plan.skipped_text()})" if plan.skipped_text() else "")
        + "."
    )

    # 4. Export, check, caption.
    done = 0
    done_lock = threading.Lock()
    failures: list[str] = []

    def make(window: trim.Window) -> None:
        nonlocal done
        cancel.check()
        confidence = scenes[window.scene].confidence if 0 <= window.scene < len(scenes) else 0
        clip, problem = _finish_clip(project, source, window, canvas, options, session, "auto", confidence, cancel)
        with done_lock:
            done += 1
            if clip is None:
                result.rejected += 1
                failures.append(f"{fmt_time(window.start)}: {problem}")
            else:
                result.clips += 1
            events.stage(source.id, f"Cutting clips {done}/{len(plan.windows)}", 0.7 + 0.3 * done / len(plan.windows))
        if clip is not None:
            events.clip_added(clip)

    if plan.windows:
        events.stage(source.id, f"Cutting clips 0/{len(plan.windows)}", 0.7)
        with ThreadPoolExecutor(max_workers=EXPORT_WORKERS) as pool:
            futures = [pool.submit(make, window) for window in plan.windows]
            error: Optional[BaseException] = None
            for future in futures:
                try:
                    future.result()
                except BaseException as exc:  # noqa: BLE001 - first failure wins, the rest are drained
                    if error is None:
                        error = exc
                        for other in futures:
                            other.cancel()
            if error is not None:
                project.save()
                raise error
    for failure in failures[:5]:
        events.log(f"not kept, {failure}")

    note = plan.skipped_text()
    if not scenes:
        note = "No matching scene found"
    source.scanned = record(stats.frames_checked, stats.frames_matched, note, True)
    result.note = note
    project.save()
    events.source_changed(source.id)
    return result


def manual_clip(project: Project, source: Source, start: float, options: ScanOptions) -> Clip:
    """Cut one clip starting at ``start``; raises MediaError with the trainer's objection if it fails."""
    info = source.info
    if info is None:
        raise MediaError(source.error or "the video could not be read")
    reason = info.unusable_reason()
    if reason:
        raise MediaError(reason)
    length = trim.source_seconds(info)
    start = trim.snap_to_frame(info, min(max(0.0, start), max(0.0, info.duration - length)))
    if start + length > info.duration + info.frame:
        raise MediaError("Not enough video left after this point for a full clip")
    manual = ScanOptions(
        description=options.description, caption_mode="description", caption_prefix=options.caption_prefix
    )
    clip, problem = _finish_clip(project, source, trim.Window(start, length), project.canvas, manual, None, "manual", 0, None)
    if clip is None:
        raise MediaError(f"Unsloth would refuse this clip: {problem}")
    project.save()
    return clip


def recheck_clip(project: Project, clip: Clip) -> None:
    """Run the trainer's acceptance tests again on a clip already on disk."""
    report = h3rules.check_clip(project.clip_path(clip))
    clip.ok, clip.check, clip.peak_db = report.ok, report.summary(), report.peak_db
    thumb = project.clip_thumb(clip)
    if not thumb.is_file():
        media.write_thumbnail(project.clip_path(clip), thumb, t=CLIP_THUMB_AT, width=320)
