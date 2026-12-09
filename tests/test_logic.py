"""Pure logic: cut detection rule, window planning, scene assembly, answer parsing, model scan."""

import numpy as np
import pytest

from scenetrim import detect, h3rules, media, trim
from scenetrim import lmstudio
from scenetrim.lmstudio import LMStudioError, LoadFailed, ModelEntry, Verdict, VisionSession, parse_verdict, scan_models_dir
from scenetrim.media import VideoInfo


def info(duration=60.0, fps=30.0, audio=True) -> VideoInfo:
    return VideoInfo(path="/x/v.mp4", duration=duration, width=1920, height=1080, fps=fps,
                     has_audio=audio, audio_start=0.0, audio_end=duration if audio else 0.0)  # fmt: skip


def loud(seconds: float) -> np.ndarray:
    return np.full(int(seconds * media.ENVELOPE_RATE), 0.5, dtype=np.float32)


# ---- cuts ---------------------------------------------------------------------------------


def test_sure_cut_and_lonely_spike_count_but_motion_burst_does_not():
    times = [i / 30 for i in range(60)]
    scores = [0.01] * 60
    scores[10] = 0.5  # unmistakable
    scores[25] = 0.2  # lonely medium spike: a cut between similar shots
    for i in range(40, 50):
        scores[i] = 0.2  # sustained medium values: fast motion
    cuts = media.cuts_from_scores(times, scores)
    assert cuts == [pytest.approx(10 / 30), pytest.approx(25 / 30)]


def test_shots_from_cuts():
    assert media.shots_from_cuts([2.0, 5.0], 8.0) == [(0.0, 2.0), (2.0, 5.0), (5.0, 8.0)]
    assert media.shots_from_cuts([], 8.0) == [(0.0, 8.0)]


# ---- window planning ----------------------------------------------------------------------


def test_scene_is_tiled_back_to_back_inside_its_bounds():
    v = info()
    plan = trim.plan_windows(v, [(10.0, 15.0)], loud(60))
    length = trim.source_seconds(v)
    assert len(plan.windows) == 5  # five 0.958 s clips fit in five seconds
    for a, b in zip(plan.windows, plan.windows[1:]):
        assert b.start >= a.start + a.length - 1e-6
    assert plan.windows[0].start >= 10.0 and plan.windows[-1].start + length <= 15.0 + 1e-6
    for w in plan.windows:  # starts sit on source frames
        assert w.start * v.fps == pytest.approx(round(w.start * v.fps), abs=1e-6)


def test_max_per_scene_spreads_evenly_and_gap_spaces_clips():
    v = info()
    limited = trim.plan_windows(v, [(0.0, 20.0)], loud(60), max_per_scene=3)
    assert len(limited.windows) == 3
    assert limited.windows[0].start == pytest.approx(0.0) and limited.windows[-1].start > 17.0
    spaced = trim.plan_windows(v, [(0.0, 20.0)], loud(60), gap=2.0)
    assert all(b.start - a.start >= a.length + 2.0 - 1 / 30 for a, b in zip(spaced.windows, spaced.windows[1:]))


def test_silent_stretches_are_skipped():
    v = info()
    envelope = loud(60)
    envelope[int(11.0 * 100) : int(14.0 * 100)] = 0.0  # three silent seconds inside the scene
    plan = trim.plan_windows(v, [(10.0, 16.0)], envelope)
    assert plan.skipped_silent >= 1
    for w in plan.windows:
        covered, peak = media.window_audio(envelope, v, w.start, w.length)
        assert covered and peak > h3rules.db_to_peak(-60)


def test_windows_past_the_end_of_the_audio_are_refused():
    v = info(duration=20.0)
    v.audio_end = 12.0
    plan = trim.plan_windows(v, [(10.0, 20.0)], loud(12))
    assert plan.windows and all(w.start + w.length <= 12.0 + 0.02 for w in plan.windows)
    assert plan.skipped_no_audio >= 1


def test_existing_clips_are_not_duplicated():
    v = info()
    first = trim.plan_windows(v, [(10.0, 15.0)], loud(60))
    again = trim.plan_windows(v, [(10.0, 15.0)], loud(60), existing=[(w.start, w.length) for w in first.windows])
    assert not again.windows and again.skipped_overlap >= 1


def test_retime_only_near_24_fps():
    assert trim.retimed(info(fps=23.976)) and trim.retimed(info(fps=24.0))
    assert not trim.retimed(info(fps=25.0)) and not trim.retimed(info(fps=30.0))
    assert trim.source_seconds(info(fps=30.0)) == pytest.approx(23 / 24)
    assert trim.source_seconds(info(fps=23.976)) == pytest.approx(23 / 23.976)


def test_source_slug_is_safe_and_distinct():
    a, b = trim.source_slug("/a/My Clip (1).mp4"), trim.source_slug("/b/My Clip (1).mp4")
    assert a != b and a.startswith("my-clip-1-")
    assert trim.clip_filename(a, 12.345) == f"{a}_00012345.mp4"


def test_caption_prefix():
    assert trim.build_caption("", "people in a park") == "people in a park"
    assert trim.build_caption("ohwx style", "people in a park") == "ohwx style, people in a park"
    assert trim.build_caption("ohwx:", "  people   in a park ") == "ohwx: people in a park"


# ---- scene finding ------------------------------------------------------------------------


def classifier(matching: list[tuple[float, float]], calls: list[float]):
    def classify(t: float) -> Verdict:
        calls.append(t)
        return Verdict(any(a <= t <= b for a, b in matching), 90, "x")

    return classify


def test_finds_scene_and_tightens_its_edges():
    v = info(duration=30.0)
    calls: list[float] = []
    scenes, stats = detect.find_scenes(
        v, [], classifier([(10.3, 20.6)], calls), interval=1.0, min_confidence=70, min_length=0.96, workers=2
    )
    assert len(scenes) == 1
    assert scenes[0].start == pytest.approx(10.3, abs=detect.EDGE_PRECISION)
    assert scenes[0].end == pytest.approx(20.6, abs=detect.EDGE_PRECISION)
    assert scenes[0].start >= 10.3 and scenes[0].end <= 20.6  # never wider than the truth
    assert stats.frames_checked == len(calls)


def test_scenes_never_cross_a_cut_and_short_shots_are_not_sampled():
    v = info(duration=30.0)
    calls: list[float] = []
    cuts = [10.0, 10.5, 20.0]  # a half-second shot between two long ones
    scenes, stats = detect.find_scenes(
        v, cuts, classifier([(0.0, 30.0)], calls), interval=1.0, min_confidence=70, min_length=0.96, workers=2
    )
    margin = detect.CUT_MARGIN_FRAMES * v.frame
    assert stats.shots == 4 and stats.shots_too_short == 1
    assert not any(10.0 < t < 10.5 for t in calls)
    assert len(scenes) == 3
    for scene in scenes:
        for cut in cuts:
            assert not (scene.start < cut < scene.end)
            assert abs(scene.start - cut) >= margin - 1e-9 and abs(scene.end - cut) >= margin - 1e-9


def test_confidence_threshold_applies():
    v = info(duration=10.0)
    weak = lambda t: Verdict(True, 40, "maybe")  # noqa: E731
    scenes, _ = detect.find_scenes(v, [], weak, interval=1.0, min_confidence=70, min_length=0.96)
    assert scenes == []
    scenes, _ = detect.find_scenes(v, [], weak, interval=1.0, min_confidence=30, min_length=0.96)
    assert len(scenes) == 1


# ---- model answers and folder scan --------------------------------------------------------


@pytest.mark.parametrize(
    "text, match, confidence",
    [
        ('{"seen": "two people on a bench", "match": true, "confidence": 92}', True, 92),
        ('```json\n{"seen": "a street", "match": false, "confidence": 88}\n```', False, 88),
        ('<think>hmm</think>{"match": "yes", "confidence": "75", "seen": ""}', True, 75),
        ("Sure! match: true, confidence: 60", True, 60),
        ('{"seen": "x", "match": true, "confidence": 0.9}', True, 90),
    ],
)
def test_parse_verdict(text, match, confidence):
    verdict = parse_verdict(text)
    assert verdict is not None and verdict.match is match and verdict.confidence == confidence


def test_parse_verdict_gives_up_on_noise():
    assert parse_verdict("I cannot help with that.") is None
    assert parse_verdict("") is None


def test_scan_models_dir(tmp_path):
    def gguf(path, size=60_000_000):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            handle.truncate(size)

    gguf(tmp_path / "pub" / "vlm" / "vlm-Q8_0.gguf")
    gguf(tmp_path / "pub" / "vlm" / "mmproj-vlm-f16.gguf")
    gguf(tmp_path / "pub" / "text" / "text-Q4.gguf")
    gguf(tmp_path / "pub" / "split" / "big-00001-of-00002.gguf")
    gguf(tmp_path / "pub" / "split" / "big-00002-of-00002.gguf")
    gguf(tmp_path / "pub" / "stub" / "stub.gguf", size=1000)
    found = {entry.rel_path: entry for entry in scan_models_dir(tmp_path)}
    assert set(found) == {"pub/vlm/vlm-Q8_0.gguf", "pub/text/text-Q4.gguf", "pub/split/big-00001-of-00002.gguf"}
    assert found["pub/vlm/vlm-Q8_0.gguf"].vision is True
    assert found["pub/text/text-Q4.gguf"].vision is False
    assert found["pub/split/big-00001-of-00002.gguf"].size_bytes == 120_000_000


class _FlakyClient:
    """Stands in for LMStudio: the first `failures` loads fail the way an aborted load does."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.loads = 0

    def ensure_server(self) -> None:
        pass

    def loaded_instance(self, _key: str):
        return None

    def load(self, _entry) -> str:
        self.loads += 1
        if self.loads <= self.failures:
            raise LMStudioError("Error: Engine protocol startup was aborted.")
        return "instance-1"

    def chat(self, *_args, **_kwargs):
        return '{"seen": "a dog", "match": true, "confidence": 90}', False


def _session(client):
    entry = ModelEntry(key="m", rel_path="pub/repo/m.gguf", name="M", publisher="pub", size_bytes=1, vision=True)
    return VisionSession(client, entry)


def test_an_aborted_model_load_is_tried_once_more(monkeypatch):
    monkeypatch.setattr(lmstudio, "LOAD_RETRY_PAUSE", 0.0)
    client = _FlakyClient(failures=1)
    session = _session(client)
    assert session.classify(b"jpeg", "a dog").match
    assert client.loads == 2 and session.loaded_by_us


def test_a_model_that_will_not_load_is_not_retried_by_every_thread(monkeypatch):
    monkeypatch.setattr(lmstudio, "LOAD_RETRY_PAUSE", 0.0)
    client = _FlakyClient(failures=99)
    session = _session(client)
    for _ in range(3):
        with pytest.raises(LoadFailed):
            session.classify(b"jpeg", "a dog")
    assert client.loads == 2
