"""Find the stretches of a video that show a described scene.

The video is first split into shots at its hard cuts, so no clip can ever straddle a cut. Inside
each shot, frames are sampled at a fixed interval and shown to the vision model; runs of matching
samples become scenes, and each interior edge of a run is tightened by bisection.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from .lmstudio import Verdict
from .media import CancelToken, Cancelled, VideoInfo, shots_from_cuts

# Frames kept clear on each side of a cut, in case the cut lands a frame off or is a short blend.
CUT_MARGIN_FRAMES = 2
# Stop tightening a scene edge once it is known to this many seconds.
EDGE_PRECISION = 0.25


@dataclass
class Scene:
    start: float
    end: float
    confidence: int = 0
    seen: str = ""

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "confidence": self.confidence, "seen": self.seen}

    @classmethod
    def from_dict(cls, data: dict) -> "Scene":
        return cls(
            float(data.get("start", 0.0)),
            float(data.get("end", 0.0)),
            int(data.get("confidence", 0)),
            str(data.get("seen", "")),
        )


@dataclass
class DetectStats:
    shots: int = 0
    shots_too_short: int = 0
    frames_checked: int = 0
    frames_matched: int = 0


def sample_times(start: float, end: float, interval: float) -> list[float]:
    """Evenly spaced sample points covering [start, end], both ends included."""
    steps = max(1, int(round((end - start) / max(interval, 1e-3))))
    return [start + (end - start) * k / steps for k in range(steps + 1)]


def usable_shots(info: VideoInfo, cuts: list[float], min_length: float) -> tuple[list[tuple[float, float]], int]:
    """Shots trimmed by the cut margin and long enough for one clip; plus how many were too short."""
    margin = CUT_MARGIN_FRAMES * info.frame
    usable: list[tuple[float, float]] = []
    too_short = 0
    for shot_start, shot_end in shots_from_cuts(cuts, info.duration):
        start = shot_start + (margin if shot_start > 0 else 0.0)
        end = shot_end - (margin if shot_end < info.duration else 0.0)
        if end - start >= min_length:
            usable.append((start, end))
        else:
            too_short += 1
    return usable, too_short


def find_scenes(
    info: VideoInfo,
    cuts: list[float],
    classify: Callable[[float], Verdict],
    *,
    interval: float,
    min_confidence: int,
    min_length: float,
    workers: int = 4,
    cancel: Optional[CancelToken] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    on_sample: Optional[Callable[[float, Verdict, bool], None]] = None,
) -> tuple[list[Scene], DetectStats]:
    """Return the matching scenes of one video, in time order."""
    stats = DetectStats()
    shots, stats.shots_too_short = usable_shots(info, cuts, min_length)
    stats.shots = len(shots) + stats.shots_too_short
    plans = [sample_times(start, end, interval) for start, end in shots]
    verdicts: dict[float, Verdict] = {}
    counting = threading.Lock()

    def positive(verdict: Verdict) -> bool:
        return verdict.match and verdict.confidence >= min_confidence

    def ask(t: float) -> Verdict:
        if cancel is not None:
            cancel.check()
        verdict = classify(t)
        hit = positive(verdict)
        with counting:
            stats.frames_checked += 1
            stats.frames_matched += int(hit)
        if on_sample is not None:
            on_sample(t, verdict, hit)
        return verdict

    def refine(negative_t: float, positive_t: float) -> float:
        """Bisect between a non-matching and a matching sample; return the matching side's edge."""
        lo, hi = negative_t, positive_t
        while abs(hi - lo) > EDGE_PRECISION:
            mid = (lo + hi) / 2
            if positive(ask(mid)):
                hi = mid
            else:
                lo = mid
        return hi

    def run_all(jobs: list[tuple], total_hint: int, done_offset: int) -> list:
        """Run (fn, *args) jobs on the pool, reporting progress and honouring cancellation."""
        results: list = [None] * len(jobs)
        if not jobs:
            return results
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(job[0], *job[1:]): index for index, job in enumerate(jobs)}
            pending = set(futures)
            finished = 0
            try:
                while pending:
                    done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    if cancel is not None and cancel.cancelled:
                        raise Cancelled()
                    for future in done:
                        results[futures[future]] = future.result()
                        finished += 1
                    if progress is not None and done:
                        progress(done_offset + finished, total_hint)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
        return results

    all_times = [t for times in plans for t in times]
    total = len(all_times)
    answers = run_all([(ask, t) for t in all_times], total, 0)
    for t, verdict in zip(all_times, answers):
        verdicts[t] = verdict

    # Collect matching runs per shot and the interior edges that need tightening.
    runs: list[dict] = []
    edge_jobs: list[tuple] = []
    for times in plans:
        flags = [positive(verdicts[t]) for t in times]
        index = 0
        while index < len(flags):
            if not flags[index]:
                index += 1
                continue
            first = index
            while index + 1 < len(flags) and flags[index + 1]:
                index += 1
            last = index
            index += 1
            run = {"times": times[first : last + 1], "start": times[first], "end": times[last]}
            if first > 0:
                run["start_job"] = len(edge_jobs)
                edge_jobs.append((refine, times[first - 1], times[first]))
            if last < len(flags) - 1:
                run["end_job"] = len(edge_jobs)
                edge_jobs.append((refine, times[last + 1], times[last]))
            runs.append(run)

    edges = run_all(edge_jobs, total + len(edge_jobs), total)

    scenes: list[Scene] = []
    for run in runs:
        start = edges[run["start_job"]] if "start_job" in run else run["start"]
        end = edges[run["end_job"]] if "end_job" in run else run["end"]
        if end - start < min_length:
            continue
        hits = [verdicts[t] for t in run["times"]]
        best = max(hits, key=lambda v: v.confidence)
        scenes.append(Scene(start, end, min(v.confidence for v in hits), best.seen))
    scenes.sort(key=lambda scene: scene.start)
    return scenes, stats
