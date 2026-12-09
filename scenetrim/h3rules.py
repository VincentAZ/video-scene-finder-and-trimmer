"""What Unsloth's MiniMax-H3 trainer does to a clip, and a checker that applies the same tests.

The numbers below are facts read from Unsloth Studio 2026.11.11
(studio/backend/core/training/diffusion_h3_clips.py and diffusion_h3_trainer.py):

* a clip is resampled to 24 fps and only its first 22 frames (0.92 s) are trained;
* the soundtrack is read at 32 kHz stereo for 37 audio latents (0.925 s); a clip with no audio
  track, with audio that stops more than 1 % short of that, or whose audio never rises above
  -80 dBFS is refused;
* every clip is centre cover-cropped onto ONE canvas taken from the first clip's aspect ratio:
  768 px short edge, at most 768x1344 pixels, both sides multiples of 32, aspect 1:4 .. 4:1;
* a clip longer than 1.05 x 0.92 s only draws a "trim it" warning, the rest is ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

FPS = 24
TRAIN_FRAMES = 22
# One frame more than the trainer reads: 23/24 s covers the 0.925 s audio window with room for a
# codec's ragged tail, and stays under the 0.9625 s length that triggers the "trim it" warning.
EXPORT_FRAMES = 23
EXPORT_SECONDS = EXPORT_FRAMES / FPS
TRAIN_SECONDS = TRAIN_FRAMES / FPS

AUDIO_RATE = 32000
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_TARGET_SAMPLES = int(round(TRAIN_FRAMES / FPS * AUDIO_LATENTS_PER_SECOND)) * (
    AUDIO_RATE // AUDIO_LATENTS_PER_SECOND
)
AUDIO_TARGET_SECONDS = AUDIO_TARGET_SAMPLES / AUDIO_RATE
MAX_AUDIO_PAD_FRACTION = 0.01
SILENT_PEAK = 1e-4  # -80 dBFS

SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
CANVAS_MULTIPLE = 32
MIN_ASPECT = 1 / 4
MAX_ASPECT = 4.0
LONG_CLIP_FACTOR = 1.05

CLIP_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"})

# (label, width units, height units)
ASPECT_PRESETS: tuple[tuple[str, int, int], ...] = (
    ("16:9", 16, 9),
    ("9:16", 9, 16),
    ("1:1", 1, 1),
    ("4:3", 4, 3),
    ("3:4", 3, 4),
    ("3:2", 3, 2),
    ("2:3", 2, 3),
    ("21:9", 21, 9),
)


def canvas_for_aspect(aspect_w: float, aspect_h: float, short_edge: int = SHORT_EDGE) -> tuple[int, int]:
    """(width, height) of the canvas the trainer builds for a clip of this aspect ratio."""
    if aspect_w <= 0 or aspect_h <= 0:
        raise ValueError("aspect ratio must be positive")
    ratio = aspect_w / aspect_h
    if not MIN_ASPECT <= ratio <= MAX_ASPECT:
        raise ValueError(f"aspect ratio {ratio:.2f}:1 is outside the 1:4 .. 4:1 range MiniMax-H3 accepts")
    max_pixels = int(MAX_PIXELS * (short_edge / SHORT_EDGE) ** 2)
    if ratio >= 1.0:
        width, height = short_edge * ratio, float(short_edge)
    else:
        width, height = float(short_edge), short_edge / ratio
    area = width * height
    if area > max_pixels:
        scale = math.sqrt(max_pixels / area)
        width, height = width * scale, height * scale

    def snap(value: float) -> int:
        return max(CANVAS_MULTIPLE, round(value / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)

    return snap(width), snap(height)


def closest_preset(width: int, height: int) -> str:
    """Label of the preset whose aspect ratio is nearest (in log space) to width:height."""
    if width <= 0 or height <= 0:
        return ASPECT_PRESETS[0][0]
    target = math.log(width / height)
    return min(ASPECT_PRESETS, key=lambda p: abs(math.log(p[1] / p[2]) - target))[0]


def preset_canvas(label: str) -> tuple[int, int]:
    for name, w, h in ASPECT_PRESETS:
        if name == label:
            return canvas_for_aspect(w, h)
    raise KeyError(label)


def cover_crop_box(src_w: int, src_h: int, canvas_w: int, canvas_h: int) -> tuple[float, float, float, float]:
    """Centre region of the source (x, y, w, h in source pixels) that survives the cover-crop."""
    scale = max(canvas_w / src_w, canvas_h / src_h)
    crop_w = min(src_w, canvas_w / scale)
    crop_h = min(src_h, canvas_h / scale)
    return (src_w - crop_w) / 2, (src_h - crop_h) / 2, crop_w, crop_h


def peak_to_db(peak: float) -> float:
    return -120.0 if peak <= 1e-6 else 20.0 * math.log10(peak)


def db_to_peak(db: float) -> float:
    return 10.0 ** (db / 20.0)


@dataclass
class ClipReport:
    """Outcome of running the trainer's acceptance tests on one file."""

    ok: bool = False
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    frames: int = 0  # frames available at 24 fps, counted up to TRAIN_FRAMES
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0
    audio_seconds: float = 0.0  # audio available in the training window, capped at the target
    peak_db: float = -120.0

    def summary(self) -> str:
        if self.ok:
            text = (
                f"{self.frames}/{TRAIN_FRAMES} frames @ {self.fps:.3g} fps · {self.width}×{self.height} · "
                f"audio {self.audio_seconds:.3f}s, peak {self.peak_db:.0f} dB"
            )
            return text + (" · " + "; ".join(self.notes) if self.notes else "")
        return "; ".join(self.problems) or "not checked"


def check_clip(path: str | Path) -> ClipReport:
    """Decode a clip the way the trainer does and report whether it would be accepted."""
    import av
    import numpy as np

    report = ClipReport()
    name = Path(path).name
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                report.problems.append("no video track")
                return report
            if not container.streams.audio:
                report.problems.append("no audio track (silent clips are refused)")
                return report
            stream = container.streams.video[0]
            source_fps = float(stream.average_rate or stream.guessed_rate or FPS) or float(FPS)
            report.fps = source_fps
            try:
                if stream.duration is not None and stream.time_base is not None:
                    report.duration = float(stream.duration * stream.time_base)
                elif container.duration:
                    report.duration = container.duration / 1_000_000.0
            except Exception:  # noqa: BLE001 - duration only feeds a note
                report.duration = 0.0

            # The trainer walks the decoded frames and keeps the one at floor(k * fps / 24) for k = 0..21.
            kept = 0
            for index, frame in enumerate(container.decode(video=0)):
                if index == 0:
                    report.width, report.height = frame.width, frame.height
                if kept >= TRAIN_FRAMES:
                    break
                while kept < TRAIN_FRAMES and int(kept * source_fps / FPS) <= index:
                    kept += 1
            report.frames = kept

        if report.frames < TRAIN_FRAMES:
            report.problems.append(
                f"only {report.frames} frames at {FPS} fps, the trainer needs {TRAIN_FRAMES}"
            )
        if report.width and report.height:
            ratio = report.width / report.height
            if not MIN_ASPECT <= ratio <= MAX_ASPECT:
                report.problems.append(f"aspect ratio {ratio:.2f}:1 is outside 1:4 .. 4:1")
        if report.duration > TRAIN_SECONDS * LONG_CLIP_FACTOR:
            report.notes.append(
                f"{report.duration:.2f}s long: only the first {TRAIN_SECONDS:.2f}s trains"
            )

        resampler = av.AudioResampler(format="flt", layout="stereo", rate=AUDIO_RATE)
        blocks = []
        have = 0
        with av.open(str(path)) as container:
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    block = resampled.to_ndarray().reshape(-1, 2)
                    blocks.append(block)
                    have += block.shape[0]
                if have >= AUDIO_TARGET_SAMPLES:
                    break
            if have < AUDIO_TARGET_SAMPLES:
                for resampled in resampler.resample(None):
                    block = resampled.to_ndarray().reshape(-1, 2)
                    blocks.append(block)
                    have += block.shape[0]
        if not blocks:
            report.problems.append("the audio track decodes to no samples")
        else:
            samples = np.concatenate(blocks, axis=0)[:AUDIO_TARGET_SAMPLES]
            report.audio_seconds = samples.shape[0] / AUDIO_RATE
            missing = AUDIO_TARGET_SAMPLES - samples.shape[0]
            if missing > MAX_AUDIO_PAD_FRACTION * AUDIO_TARGET_SAMPLES:
                report.problems.append(
                    f"audio covers {report.audio_seconds:.2f}s of the {AUDIO_TARGET_SECONDS:.3f}s "
                    f"the trainer reads"
                )
            peak = float(np.max(np.abs(samples))) if samples.size else 0.0
            report.peak_db = peak_to_db(peak)
            if peak <= SILENT_PEAK:
                report.problems.append("the soundtrack is silent all the way through")
    except Exception as exc:  # noqa: BLE001 - an unreadable file is a failed check, not a crash
        report.problems.append(f"cannot decode {name}: {exc}")
    report.ok = not report.problems
    return report
