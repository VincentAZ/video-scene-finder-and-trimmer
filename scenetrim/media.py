"""ffmpeg / ffprobe plumbing: probing, frame grabs, shot cuts and the audio loudness envelope.

All times are seconds from the start of the container, which is the clock ``ffmpeg -ss`` and the
player both use.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import h3rules

VIDEO_EXTS = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mts", ".m2ts", ".ts", ".mpg", ".mpeg", ".wmv", ".flv", ".3gp"}
)

# Loudness envelope resolution: one peak value per 10 ms of audio.
ENVELOPE_RATE = 100
_ENVELOPE_BLOCK = h3rules.AUDIO_RATE // ENVELOPE_RATE

# Shot-cut detection on ffmpeg's scene score (0..1). A hard cut is one tall, lonely spike; fast
# motion is a run of medium values. Anything at or above CUT_SURE is a cut; a spike between
# CUT_MAYBE and CUT_SURE counts only when it towers over the frames around it.
CUT_SURE = 0.30
CUT_MAYBE = 0.10
CUT_ISOLATION = 3.0
CUT_NEIGHBOURS = 4

Progress = Optional[Callable[[float], None]]


class MediaError(RuntimeError):
    pass


class Cancelled(Exception):
    pass


class CancelToken:
    """Shared stop flag that also kills the ffmpeg processes started under it."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            procs = list(self._procs)
        for proc in procs:
            try:
                proc.kill()
            except OSError:
                pass

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise Cancelled()

    def wait(self, seconds: float) -> bool:
        return self._event.wait(seconds)

    def add(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.add(proc)
        if self._event.is_set():
            try:
                proc.kill()
            except OSError:
                pass

    def discard(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(proc)


def tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} was not found on PATH. Install ffmpeg (sudo apt install ffmpeg).")
    return path


def _float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if result == result else default  # NaN guard


def _ratio(text, default: float = 0.0) -> float:
    try:
        num, _, den = str(text).partition("/")
        num_f, den_f = float(num), float(den) if den else 1.0
        return num_f / den_f if den_f else default
    except (TypeError, ValueError):
        return default


@dataclass
class VideoInfo:
    path: str
    duration: float = 0.0  # end of the video track
    width: int = 0  # as displayed: rotation and pixel aspect applied
    height: int = 0
    fps: float = 0.0
    vcodec: str = ""
    has_audio: bool = False
    acodec: str = ""
    audio_start: float = 0.0
    audio_end: float = 0.0
    sar: float = 1.0
    interlaced: bool = False
    hdr: bool = False
    size_bytes: int = 0
    mtime: float = 0.0

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def stamp(self) -> str:
        """Changes when the file on disk does, so cached analysis can be invalidated."""
        return f"{self.size_bytes}-{int(self.mtime)}"

    @property
    def frame(self) -> float:
        return 1.0 / self.fps if self.fps > 0 else 1.0 / h3rules.FPS

    @property
    def aspect_ok(self) -> bool:
        if not self.width or not self.height:
            return False
        return h3rules.MIN_ASPECT <= self.width / self.height <= h3rules.MAX_ASPECT

    def unusable_reason(self) -> str:
        """Why no training clip can come from this file, or '' when it is fine."""
        if not self.has_audio:
            return "No audio track: Unsloth refuses silent clips"
        if not self.aspect_ok:
            return "Aspect ratio outside 1:4 .. 4:1"
        if self.duration < h3rules.EXPORT_SECONDS:
            return "Shorter than one training clip"
        return ""

    def unusable_label(self) -> str:
        """The same verdict in a few words, for narrow list rows."""
        if not self.has_audio:
            return "No sound, cannot be used"
        if not self.aspect_ok:
            return "Shape outside 1:4 to 4:1"
        if self.duration < h3rules.EXPORT_SECONDS:
            return "Too short for a clip"
        return ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "VideoInfo":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def probe(path: str | os.PathLike) -> VideoInfo:
    path = str(path)
    try:
        result = subprocess.run(
            [tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError("ffprobe timed out") from exc
    if result.returncode != 0:
        message = (result.stderr or "").strip().splitlines()
        raise MediaError(message[-1] if message else "ffprobe could not read the file")
    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError("ffprobe returned unreadable output") from exc

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise MediaError("no video track")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    container_start = _float(fmt.get("start_time"))
    container_duration = _float(fmt.get("duration"))

    def extent(stream: dict) -> tuple[float, float]:
        start = max(0.0, _float(stream.get("start_time"), container_start) - container_start)
        length = _float(stream.get("duration"))
        end = start + length if length > 0 else container_duration
        return start, end

    _, video_end = extent(video)

    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    sar = _ratio(video.get("sample_aspect_ratio"), 1.0)
    if sar <= 0:
        sar = 1.0
    rotation = 0
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            rotation = int(round(_float(side.get("rotation"))))
    if not rotation:
        rotation = int(round(_float((video.get("tags") or {}).get("rotate"))))
    display_w, display_h = int(round(width * sar)), height
    if abs(rotation) % 180 == 90:
        display_w, display_h = display_h, display_w

    fps = _ratio(video.get("avg_frame_rate"))
    if fps <= 0 or fps > 1000:
        fps = _ratio(video.get("r_frame_rate"))
    if fps <= 0 or fps > 1000:
        fps = float(h3rules.FPS)

    info = VideoInfo(
        path=path,
        duration=video_end,
        width=display_w,
        height=display_h,
        fps=fps,
        vcodec=str(video.get("codec_name") or ""),
        sar=sar,
        interlaced=str(video.get("field_order") or "") in {"tt", "bb", "tb", "bt"},
        hdr=str(video.get("color_transfer") or "") in {"smpte2084", "arib-std-b67"},
    )
    if audio is not None:
        info.has_audio = True
        info.acodec = str(audio.get("codec_name") or "")
        info.audio_start, info.audio_end = extent(audio)
    try:
        stat = os.stat(path)
        info.size_bytes, info.mtime = stat.st_size, stat.st_mtime
    except OSError:
        pass
    return info


def is_video_file(path: str | os.PathLike) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def find_videos(folder: str | os.PathLike, recursive: bool = True) -> list[str]:
    root = Path(folder)
    walker = root.rglob("*") if recursive else root.glob("*")
    found = []
    for entry in walker:
        if any(part.startswith(".") for part in entry.relative_to(root).parts):
            continue
        if entry.is_file() and is_video_file(entry):
            found.append(str(entry))
    return sorted(found, key=str.lower)


# --------------------------------------------------------------------------------------------
# Filters


def base_filters(info: VideoInfo) -> list[str]:
    """Bring any source to progressive, SDR, square-pixel frames in display orientation."""
    filters: list[str] = []
    if info.interlaced:
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
    if info.hdr:
        filters.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
        )
    if abs(info.sar - 1.0) > 0.01:
        filters.append("scale=w=trunc(iw*sar/2)*2:h=ih")
    return filters


def cover_filters(width: int, height: int) -> list[str]:
    """Centre cover-crop to width x height: fill the canvas, cut the overflow, never stretch."""
    return [
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos",
        f"crop={width}:{height}",
        "setsar=1",
    ]


def preview_size(canvas: tuple[int, int], long_edge: int) -> tuple[int, int]:
    """A small even-sized frame with the canvas's aspect ratio."""
    width, height = canvas
    scale = min(1.0, long_edge / max(width, height))
    return max(2, int(round(width * scale / 2)) * 2), max(2, int(round(height * scale / 2)) * 2)


# --------------------------------------------------------------------------------------------
# Process helpers


def _run_capture(cmd: list[str], cancel: Optional[CancelToken], timeout: float) -> tuple[int, bytes, str]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    if cancel is not None:
        cancel.add(proc)
    try:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            raise MediaError("ffmpeg timed out") from None
    finally:
        if cancel is not None:
            cancel.discard(proc)
    if cancel is not None:
        cancel.check()
    return proc.returncode, out, err.decode("utf-8", "replace")


def _last_line(text: str, fallback: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else fallback


def grab_frame(
    info: VideoInfo,
    t: float,
    size: tuple[int, int],
    cancel: Optional[CancelToken] = None,
    quality: int = 4,
) -> Optional[bytes]:
    """JPEG of the frame shown at time t, cover-cropped to ``size``. None when nothing decodes there."""
    t = max(0.0, min(t, info.duration - 1.5 * info.frame))
    filters = base_filters(info) + cover_filters(*size)
    cmd = [
        tool("ffmpeg"), "-v", "error", "-nostdin",
        "-ss", f"{t:.4f}", "-i", info.path,
        "-map", "0:v:0", "-frames:v", "1", "-vf", ",".join(filters),
        "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", str(quality), "-",
    ]  # fmt: skip
    code, out, _ = _run_capture(cmd, cancel, timeout=120)
    return out if code == 0 and out else None


def write_thumbnail(
    src: str | os.PathLike, dest: str | os.PathLike, t: float = 0.0, width: int = 320, representative: bool = False
) -> bool:
    """One JPEG frame at time t. ``representative`` picks the most typical of the next ~3 s
    instead, which steps over black frames and fades."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    chain = f"scale={width}:-2"
    if representative:
        chain = "thumbnail=90," + chain
    cmd = [
        tool("ffmpeg"), "-v", "error", "-nostdin", "-y",
        "-ss", f"{max(0.0, t):.3f}", "-i", str(src),
        "-map", "0:v:0", "-frames:v", "1", "-vf", chain, "-q:v", "4", str(dest),
    ]  # fmt: skip
    try:
        code, _, _ = _run_capture(cmd, None, timeout=60)
    except MediaError:
        return False
    return code == 0 and dest.is_file() and dest.stat().st_size > 0


# --------------------------------------------------------------------------------------------
# Shot cuts


def cuts_from_scores(times: list[float], scores: list[float]) -> list[float]:
    """Times of the first frame of each new shot."""
    cuts: list[float] = []
    count = min(len(times), len(scores))
    for i in range(1, count):
        score = scores[i]
        if score < CUT_MAYBE:
            continue
        if score < CUT_SURE:
            lo, hi = max(1, i - CUT_NEIGHBOURS), min(count, i + CUT_NEIGHBOURS + 1)
            around = max((scores[j] for j in range(lo, hi) if j != i), default=0.0)
            if score < CUT_ISOLATION * around:
                continue
        cuts.append(times[i])
    return cuts


def detect_cuts(info: VideoInfo, cancel: Optional[CancelToken] = None, progress: Progress = None) -> list[float]:
    """Decode the whole video once at low resolution and return its hard-cut times."""
    cmd = [
        tool("ffmpeg"), "-v", "error", "-nostdin",
        "-i", info.path, "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", "scale=320:-2,select='gte(scene,0)',metadata=print:file=-",
        "-f", "null", "-",
    ]  # fmt: skip
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, bufsize=1
    )
    if cancel is not None:
        cancel.add(proc)
    errors: list[str] = []
    drain = threading.Thread(target=lambda: errors.extend(proc.stderr.readlines()), daemon=True)
    drain.start()
    times: list[float] = []
    scores: list[float] = []
    try:
        for line in proc.stdout:
            if line.startswith("frame:"):
                _, _, stamp = line.rpartition("pts_time:")
                times.append(_float(stamp.strip()))
                if progress is not None and info.duration > 0 and len(times) % 50 == 0:
                    progress(min(1.0, times[-1] / info.duration))
            elif line.startswith("lavfi.scene_score="):
                scores.append(_float(line.partition("=")[2].strip()))
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        if cancel is not None:
            cancel.discard(proc)
    drain.join(timeout=5)
    if cancel is not None:
        cancel.check()
    if proc.returncode != 0 and not times:
        raise MediaError(_last_line("".join(errors), "ffmpeg could not decode the video"))
    if progress is not None:
        progress(1.0)
    return cuts_from_scores(times, scores)


def shots_from_cuts(cuts: list[float], duration: float) -> list[tuple[float, float]]:
    edges = [0.0] + sorted(c for c in cuts if 0.0 < c < duration) + [duration]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


# --------------------------------------------------------------------------------------------
# Audio envelope


def audio_envelope(
    info: VideoInfo, cancel: Optional[CancelToken] = None, progress: Progress = None
) -> np.ndarray:
    """Peak sample value per 10 ms block on the container clock (silence where there is no audio)."""
    if not info.has_audio:
        return np.zeros(0, dtype=np.float32)
    cmd = [
        tool("ffmpeg"), "-v", "error", "-nostdin",
        "-i", info.path, "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-af", f"aresample={h3rules.AUDIO_RATE}:async=1:first_pts=0",
        "-ac", "2", "-f", "f32le", "-",
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    if cancel is not None:
        cancel.add(proc)
    errors: list[bytes] = []
    drain = threading.Thread(target=lambda: errors.append(proc.stderr.read()), daemon=True)
    drain.start()
    block_bytes = _ENVELOPE_BLOCK * 2 * 4
    chunk_bytes = block_bytes * ENVELOPE_RATE * 4  # four seconds per read
    peaks: list[np.ndarray] = []
    pending = b""
    total_blocks = 0
    try:
        while True:
            data = proc.stdout.read(chunk_bytes)
            if not data:
                break
            data = pending + data
            usable = len(data) - len(data) % block_bytes
            pending = data[usable:]
            if usable:
                block = np.frombuffer(data[:usable], dtype="<f4").reshape(-1, _ENVELOPE_BLOCK * 2)
                peaks.append(np.abs(block).max(axis=1))
                total_blocks += block.shape[0]
                if progress is not None and info.duration > 0:
                    progress(min(1.0, total_blocks / ENVELOPE_RATE / info.duration))
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        if cancel is not None:
            cancel.discard(proc)
    drain.join(timeout=5)
    if cancel is not None:
        cancel.check()
    if len(pending) >= 8:
        tail = np.frombuffer(pending[: len(pending) - len(pending) % 4], dtype="<f4")
        peaks.append(np.array([np.abs(tail).max()], dtype=np.float32))
    if not peaks:
        if proc.returncode != 0:
            raise MediaError(_last_line(b"".join(errors).decode("utf-8", "replace"), "ffmpeg could not decode the audio"))
        return np.zeros(0, dtype=np.float32)
    envelope = np.concatenate(peaks).astype(np.float32)
    # Decoders can emit NaN/inf on damaged audio; treat those blocks as silent rather than loud.
    return np.nan_to_num(envelope, nan=0.0, posinf=0.0, neginf=0.0)


def window_audio(envelope: np.ndarray, info: VideoInfo, start: float, length: float) -> tuple[bool, float]:
    """(does real audio cover [start, start+length], peak sample value inside it)."""
    end = start + length
    lo = int(start * ENVELOPE_RATE)
    hi = int(np.ceil(end * ENVELOPE_RATE))
    slack = 1.5 / ENVELOPE_RATE
    covered = (
        info.has_audio
        and start >= info.audio_start - slack
        and end <= min(info.audio_end, len(envelope) / ENVELOPE_RATE) + slack
    )
    if lo >= len(envelope):
        return False, 0.0
    peak = float(envelope[lo : min(hi, len(envelope))].max(initial=0.0))
    return covered, peak
