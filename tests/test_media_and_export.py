"""ffmpeg-backed pieces on small synthetic videos, ending with the trainer's own acceptance tests."""

import pytest

from scenetrim import h3rules, media, pipeline, trim
from scenetrim.lmstudio import Verdict
from scenetrim.project import Project

CANVAS = h3rules.preset_canvas("16:9")


def test_probe(video_30, video_no_audio):
    v = media.probe(video_30)
    assert (v.width, v.height) == (640, 360) and v.fps == pytest.approx(30)
    assert v.has_audio and v.duration == pytest.approx(6.0, abs=0.1) and v.unusable_reason() == ""
    silent = media.probe(video_no_audio)
    assert not silent.has_audio and "audio" in silent.unusable_reason().lower()


def test_envelope_and_silence(video_30, video_silent_track):
    v = media.probe(video_30)
    envelope = media.audio_envelope(v)
    assert len(envelope) == pytest.approx(600, abs=5) and envelope.max() > 0.05
    mute = media.probe(video_silent_track)
    assert media.audio_envelope(mute).max() <= h3rules.SILENT_PEAK
    assert trim.plan_windows(mute, [(0.0, 6.0)], media.audio_envelope(mute)).windows == []


def test_cut_detection_finds_the_hard_cut(video_two_shots):
    v = media.probe(video_two_shots)
    cuts = media.detect_cuts(v)
    assert len(cuts) == 1 and cuts[0] == pytest.approx(3.0, abs=0.05)


def test_grab_frame_returns_a_cropped_jpeg(video_30):
    v = media.probe(video_30)
    size = media.preview_size(h3rules.preset_canvas("9:16"), 320)
    jpeg = media.grab_frame(v, 2.0, size)
    assert jpeg and jpeg[:2] == b"\xff\xd8"
    assert size == (182, 320)


@pytest.mark.parametrize("fixture", ["video_30", "video_24"])
def test_exported_clip_passes_the_trainers_checks(fixture, request, tmp_path):
    v = media.probe(request.getfixturevalue(fixture))
    dest = tmp_path / "clip.mp4"
    trim.export_clip(v, trim.snap_to_frame(v, 2.0), dest, CANVAS, preset="ultrafast")
    out = media.probe(dest)
    assert (out.width, out.height) == CANVAS and out.fps == pytest.approx(24)
    assert out.duration == pytest.approx(h3rules.EXPORT_SECONDS, abs=0.01)
    report = h3rules.check_clip(dest)
    assert report.ok, report.summary()
    assert report.frames == 22 and report.audio_seconds == pytest.approx(0.925) and not report.notes


def test_checker_refuses_what_the_trainer_refuses(video_no_audio, video_silent_track, tmp_path):
    assert any("no audio" in p for p in h3rules.check_clip(video_no_audio).problems)
    assert any("silent" in p for p in h3rules.check_clip(video_silent_track).problems)
    # Half a second of video is fewer than 22 frames at 24 fps.
    import subprocess

    short = tmp_path / "short.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=0.5",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", str(short)], check=True,
    )  # fmt: skip
    report = h3rules.check_clip(short)
    assert not report.ok and any("frames" in p for p in report.problems)


class FakeSession:
    """Stands in for the vision model: everything before the cut matches."""

    class entry:  # noqa: N801 - mimics the ModelEntry attributes the pipeline reads
        rel_path = "fake/model.gguf"
        name = "fake"

    def classify(self, _image: bytes, _description: str) -> Verdict:
        raise AssertionError("replaced per test")


def test_scan_source_end_to_end(video_two_shots, tmp_path, monkeypatch):
    project = Project(tmp_path / "dataset")
    source, new = project.add_source(video_two_shots)
    assert new
    pipeline.probe_source(project, source)

    asked: list[float] = []
    session = FakeSession()
    # The first shot (0-3 s) is "the scene"; identify it by the time each frame was grabbed at.
    real_grab = media.grab_frame

    def grab(info, t, size, cancel=None, quality=4):
        asked.append(t)
        return real_grab(info, t, size, cancel, quality)

    monkeypatch.setattr(media, "grab_frame", grab)
    session.classify = lambda image, description: Verdict(asked[-1] < 3.0, 95, "test pattern")

    options = pipeline.ScanOptions(description="a test pattern", caption_prefix="tok")
    monkeypatch.setattr(pipeline, "VISION_WORKERS", 1)  # keeps asked[-1] in step with classify
    result = pipeline.scan_source(project, source, session, options, media.CancelToken())

    assert result.scenes == 1 and result.clips == 3 and result.rejected == 0
    clips = project.clips_of(source.id)
    assert [c.ok for c in clips] == [True, True, True]
    assert all(c.start + c.length <= 3.0 for c in clips)  # nothing reaches the cut
    for clip in clips:
        path = project.clip_path(clip)
        assert path.is_file() and h3rules.check_clip(path).ok
        assert trim.read_caption(path) == "tok, a test pattern"
        assert project.clip_thumb(clip).is_file()

    # The record survives a reload, follows deletions on disk, and re-adopts stray clips.
    reloaded = Project(tmp_path / "dataset")
    assert len(reloaded.clips) == 3 and len(reloaded.sources[source.id].scenes) == 1
    project.clip_path(clips[0]).unlink()
    reloaded = Project(tmp_path / "dataset")
    assert len(reloaded.clips) == 2
    reloaded.clips = []
    reloaded.reconcile()
    assert len(reloaded.clips) == 2 and all(c.caption == "tok, a test pattern" for c in reloaded.clips)

    # A second search that keeps existing clips only refills the slot of the clip deleted above.
    project.reconcile()
    again = pipeline.scan_source(
        project, source, session, pipeline.ScanOptions(description="a test pattern", replace_existing=False),
        media.CancelToken(),
    )  # fmt: skip
    assert again.clips == 1 and len(project.clips_of(source.id)) == 3


def test_manual_clip(video_30, video_silent_track, tmp_path):
    project = Project(tmp_path / "dataset")
    source, _ = project.add_source(video_30)
    pipeline.probe_source(project, source)
    clip = pipeline.manual_clip(project, source, 1.234, pipeline.ScanOptions(description="hand picked"))
    assert clip.origin == "manual" and clip.ok and clip.caption == "hand picked"
    assert clip.start * 30 == pytest.approx(round(clip.start * 30), abs=1e-6)
    mute, _ = project.add_source(video_silent_track)
    pipeline.probe_source(project, mute)
    with pytest.raises(media.MediaError, match="silent"):
        pipeline.manual_clip(project, mute, 1.0, pipeline.ScanOptions(description="x"))
    assert len(project.clips) == 1


def _first_shot_session(monkeypatch):
    """A fake model for the two-shot video: every frame before the cut at 3 s matches."""
    asked: list[float] = []
    real_grab = media.grab_frame

    def grab(info, t, size, cancel=None, quality=4):
        asked.append(t)
        return real_grab(info, t, size, cancel, quality)

    monkeypatch.setattr(media, "grab_frame", grab)
    monkeypatch.setattr(pipeline, "VISION_WORKERS", 1)  # keeps asked[-1] in step with classify
    session = FakeSession()
    session.classify = lambda image, description: Verdict(asked[-1] < 3.0, 95, "test pattern")
    return session


def test_a_stopped_search_is_known_as_unfinished_and_can_be_taken_up(video_two_shots, tmp_path, monkeypatch):
    project = Project(tmp_path / "dataset")
    source, _ = project.add_source(video_two_shots)
    pipeline.probe_source(project, source)
    session = _first_shot_session(monkeypatch)
    options = pipeline.ScanOptions(description="a test pattern")
    key = pipeline.search_key(options, session.entry.rel_path, project.canvas)
    assert pipeline.search_state(source, key) == ""

    # Stop the search (as the Stop button, or closing the app, does) once the second clip is cut.
    cancel = media.CancelToken()

    class StopAfterTwo(pipeline.Events):
        cut = 0

        def clip_added(self, clip):
            self.cut += 1
            if self.cut == 2:
                cancel.cancel()

    monkeypatch.setattr(pipeline, "EXPORT_WORKERS", 1)
    with pytest.raises(media.Cancelled):
        pipeline.scan_source(project, source, session, options, cancel, StopAfterTwo())
    assert len(project.clips_of(source.id)) == 2

    # What is on disk says so, even to a fresh start of the app after a crash.
    reloaded = Project(tmp_path / "dataset")
    again = reloaded.sources[source.id]
    assert pipeline.search_state(again, key) == "partial"
    assert len(reloaded.clips_of(again.id)) == 2

    # Taking it up again completes the set, and then the video counts as done for these settings only.
    result = pipeline.scan_source(reloaded, again, session, options, media.CancelToken())
    assert result.clips == 3 and len(reloaded.clips_of(again.id)) == 3
    assert pipeline.search_state(again, key) == "done"
    assert pipeline.search_state(Project(tmp_path / "dataset").sources[source.id], key) == "done"
    other = pipeline.search_key(pipeline.ScanOptions(description="something else"), session.entry.rel_path, project.canvas)
    assert pipeline.search_state(again, other) == ""


def test_a_new_output_folder_starts_with_the_same_videos_and_settings(video_two_shots, video_30, tmp_path, monkeypatch):
    first = Project(tmp_path / "first")
    source, _ = first.add_source(video_two_shots)
    extra, _ = first.add_source(video_30)
    for item in (source, extra):
        pipeline.probe_source(first, item)
    first.settings.update(description="a test pattern", caption_prefix="tok", min_confidence=55)
    session = _first_shot_session(monkeypatch)
    options = pipeline.ScanOptions.from_settings(first.settings)
    assert pipeline.scan_source(first, source, session, options, media.CancelToken()).clips == 3
    first.save()

    second = Project(tmp_path / "elsewhere" / "second")  # does not exist yet
    assert not second.has_state
    second.adopt(first)
    second.save()

    assert list(second.sources) == list(first.sources)
    assert second.settings["description"] == "a test pattern" and second.settings["min_confidence"] == 55
    carried = second.sources[source.id]
    assert carried.info is not None and carried.cuts == first.sources[source.id].cuts
    assert second.source_thumb(source.id).is_file() and second.envelope_path(source.id).is_file()
    # Nothing has been cut into the new folder yet, and the first folder is left exactly as it was.
    assert second.clips == [] and carried.scenes == [] and carried.scanned == {}
    assert len(Project(tmp_path / "first").clips) == 3

    # Searching there reuses the model's cached answers instead of asking again.
    session.classify = lambda image, description: (_ for _ in ()).throw(AssertionError("asked the model again"))
    result = pipeline.scan_source(second, carried, session, options, media.CancelToken())
    assert result.clips == 3 and len(list((tmp_path / "elsewhere" / "second").glob("*.mp4"))) == 3
    assert Project(tmp_path / "elsewhere" / "second").has_state
