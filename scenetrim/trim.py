"""Turn matched scenes into 23-frame, 24 fps, sound-carrying clips on the dataset canvas."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import h3rules, media
from .media import CancelToken, MediaError, VideoInfo

# Sources this close to 24 fps (23.976, 24) are re-stamped frame for frame instead of being
# resampled, so no frame is ever dropped or doubled inside a clip.
RETIME_TOLERANCE = 0.5
# When a window fails the audio test, look for the next usable start this many frames on.
_SLIDE_FRAMES = 2
SEEK_LEAD = 0.001


@dataclass
class Window:
    start: float  # seconds into the source
    length: float  # seconds of source it covers
    peak: float = 0.0
    scene: int = -1  # index of the scene it was cut from, -1 for a manual clip


@dataclass
class Plan:
    windows: list[Window] = field(default_factory=list)
    skipped_silent: int = 0
    skipped_no_audio: int = 0
    skipped_overlap: int = 0

    def skipped_text(self) -> str:
        parts = []
        if self.skipped_silent:
            parts.append(f"{self.skipped_silent} too quiet")
        if self.skipped_no_audio:
            parts.append(f"{self.skipped_no_audio} without sound for the full clip")
        if self.skipped_overlap:
            parts.append(f"{self.skipped_overlap} overlapping existing clips")
        return ", ".join(parts)


def retimed(info: VideoInfo) -> bool:
    return abs(info.fps - h3rules.FPS) <= RETIME_TOLERANCE


def source_seconds(info: VideoInfo, frames: int = h3rules.EXPORT_FRAMES) -> float:
    """How much of the source one exported clip covers."""
    return frames / (info.fps if retimed(info) else h3rules.FPS)


def snap_to_frame(info: VideoInfo, t: float) -> float:
    """Start of the first source frame at or after t (constant frame rate assumed)."""
    if info.fps <= 0:
        return max(0.0, t)
    return max(0.0, math.ceil(t * info.fps - 1e-6) / info.fps)


def _overlaps(start: float, length: float, taken: list[tuple[float, float]]) -> bool:
    for other_start, other_length in taken:
        shared = min(start + length, other_start + other_length) - max(start, other_start)
        if shared > 0.5 * min(length, other_length):
            return True
    return False


def plan_windows(
    info: VideoInfo,
    scenes: list[tuple[float, float]],
    envelope: np.ndarray,
    *,
    silence_db: float = -60.0,
    max_per_scene: int = 0,
    gap: float = 0.0,
    existing: Optional[list[tuple[float, float]]] = None,
) -> Plan:
    """Lay back-to-back clip windows inside each scene, keeping only those with usable sound."""
    plan = Plan()
    length = source_seconds(info)
    threshold = max(h3rules.SILENT_PEAK, h3rules.db_to_peak(silence_db))
    taken = list(existing or [])
    slide = _SLIDE_FRAMES * info.frame
    for index, (scene_start, scene_end) in enumerate(scenes):
        scene_end = min(scene_end, info.duration)
        found: list[Window] = []
        t = snap_to_frame(info, scene_start)
        last_reason = ""
        while t + length <= scene_end + 1e-6:
            covered, peak = media.window_audio(envelope, info, t, length)
            if not covered:
                reason = "no_audio"
            elif peak <= threshold:
                reason = "silent"
            elif _overlaps(t, length, taken):
                reason = "overlap"
            else:
                reason = ""
            if reason:
                # Count a run of rejected starts once, not once per two-frame slide.
                if reason != last_reason:
                    if reason == "no_audio":
                        plan.skipped_no_audio += 1
                    elif reason == "silent":
                        plan.skipped_silent += 1
                    else:
                        plan.skipped_overlap += 1
                last_reason = reason
                t = snap_to_frame(info, t + slide)
                continue
            last_reason = ""
            found.append(Window(start=t, length=length, peak=peak, scene=index))
            t = snap_to_frame(info, t + length + max(0.0, gap))
        if max_per_scene > 0 and len(found) > max_per_scene:
            if max_per_scene == 1:
                picks = [0]
            else:
                picks = sorted({round(i * (len(found) - 1) / (max_per_scene - 1)) for i in range(max_per_scene)})
            found = [found[i] for i in picks]
        for window in found:
            taken.append((window.start, window.length))
        plan.windows.extend(found)
    return plan


def source_slug(path: str | os.PathLike) -> str:
    """Filesystem-safe, collision-proof prefix for the clips cut from one source file."""
    stem = re.sub(r"[^A-Za-z0-9]+", "-", Path(path).stem).strip("-").lower()[:48] or "video"
    digest = hashlib.sha1(str(Path(path)).encode("utf-8")).hexdigest()[:4]
    return f"{stem}-{digest}"


def clip_filename(source_id: str, start: float) -> str:
    return f"{source_id}_{int(round(start * 1000)):08d}.mp4"


def export_clip(
    info: VideoInfo,
    start: float,
    dest: str | os.PathLike,
    canvas: tuple[int, int],
    *,
    crf: int = 14,
    preset: str = "slow",
    cancel: Optional[CancelToken] = None,
) -> None:
    """Cut EXPORT_FRAMES frames starting at ``start`` into an H.264/AAC mp4 on the canvas."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.stem + ".part" + dest.suffix)
    width, height = canvas
    filters = media.base_filters(info)
    if retimed(info):
        filters.append(f"setpts=N/({h3rules.FPS}*TB)")
    else:
        # Zero the first frame's timestamp before resampling: left a fraction of a frame late,
        # it lands on the second 24 fps tick and the encoder pads the first with a duplicate.
        filters += ["setpts=PTS-STARTPTS", f"fps={h3rules.FPS}"]
    filters += media.cover_filters(width, height)
    filters.append("format=yuv420p")
    length = source_seconds(info)
    # A millisecond early, so a start that sits exactly on a frame is never rounded past it.
    seek = max(0.0, start - SEEK_LEAD)
    cmd = [
        media.tool("ffmpeg"), "-v", "error", "-nostdin", "-y",
        "-ss", f"{seek:.6f}", "-t", f"{length + 1.0:.6f}", "-i", info.path,
        "-map", "0:v:0", "-map", "0:a:0",
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-vf", ",".join(filters),
        "-frames:v", str(h3rules.EXPORT_FRAMES), "-r", str(h3rules.FPS), "-fps_mode", "cfr",
        "-t", f"{h3rules.EXPORT_SECONDS:.6f}",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(partial),
    ]  # fmt: skip
    try:
        code, _, err = media._run_capture(cmd, cancel, timeout=600)
        if code != 0 or not partial.is_file() or partial.stat().st_size == 0:
            raise MediaError(media._last_line(err, "ffmpeg could not write the clip"))
        os.replace(partial, dest)
    finally:
        if partial.exists():
            try:
                partial.unlink()
            except OSError:
                pass


def caption_path(clip_path: str | os.PathLike) -> Path:
    return Path(clip_path).with_suffix(".txt")


def write_caption(clip_path: str | os.PathLike, caption: str) -> None:
    """Per-clip .txt sidecar: the caption source Unsloth reads first."""
    target = caption_path(clip_path)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(caption.strip() + "\n", encoding="utf-8")
    os.replace(temp, target)


def read_caption(clip_path: str | os.PathLike) -> str:
    try:
        return caption_path(clip_path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def build_caption(prefix: str, text: str) -> str:
    """Join an optional trigger/prefix with the caption body."""
    prefix, text = prefix.strip(), " ".join(text.split())
    if prefix and text:
        joiner = " " if prefix.endswith((",", ".", ":", ";")) else ", "
        return prefix + joiner + text
    return prefix or text
