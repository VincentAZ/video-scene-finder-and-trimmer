import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _make(path: Path, video: str, audio: str, seconds: float = 6.0) -> Path:
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", video.format(d=seconds)]
    if audio:
        cmd += ["-f", "lavfi", "-i", audio.format(d=seconds), "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture(scope="session")
def clips_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("videos")


@pytest.fixture(scope="session")
def video_30(clips_dir) -> Path:
    """Six seconds, 30 fps, 16:9, a 440 Hz tone throughout."""
    return _make(clips_dir / "tone30.mp4", "testsrc2=size=640x360:rate=30:duration={d}", "sine=frequency=440:duration={d}")


@pytest.fixture(scope="session")
def video_24(clips_dir) -> Path:
    return _make(clips_dir / "tone24.mp4", "testsrc2=size=640x360:rate=24:duration={d}", "sine=frequency=440:duration={d}")


@pytest.fixture(scope="session")
def video_silent_track(clips_dir) -> Path:
    """Has an audio track, but it is digital silence."""
    return _make(clips_dir / "mute.mp4", "testsrc2=size=640x360:rate=30:duration={d}", "anullsrc=r=48000:cl=stereo:d={d}")


@pytest.fixture(scope="session")
def video_no_audio(clips_dir) -> Path:
    return _make(clips_dir / "noaudio.mp4", "testsrc2=size=640x360:rate=30:duration={d}", "")


@pytest.fixture(scope="session")
def video_two_shots(clips_dir) -> Path:
    """Three seconds of one picture, then a hard cut to a very different one."""
    path = clips_dir / "twoshots.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=3",
         "-f", "lavfi", "-i", "smptebars=size=640x360:rate=30:duration=3",
         "-f", "lavfi", "-i", "sine=frequency=330:duration=6",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )  # fmt: skip
    return path
