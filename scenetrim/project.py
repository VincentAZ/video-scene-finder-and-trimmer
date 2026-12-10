"""A dataset folder and everything known about it: source videos, matched scenes, trimmed clips.

The dataset folder itself stays flat (clips plus .txt captions) because that is the layout
Unsloth reads. The app's own state lives in the hidden ``.scenetrim`` directory inside it, which
the trainer ignores.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import h3rules, trim
from .detect import Scene
from .media import VideoInfo

STATE_DIR = ".scenetrim"
_CLIP_NAME = re.compile(r"^(?P<source>.+)_(?P<ms>\d{8,})\.mp4$")

DEFAULT_SETTINGS: dict = {
    "description": "",
    "model": "",  # rel_path of the chosen model inside the LM Studio models folder
    "interval": 1.0,
    "min_confidence": 70,
    "max_per_scene": 0,
    "gap": 0.0,
    "silence_db": -60.0,
    "aspect": "16:9",
    "aspect_chosen": False,  # True once the user (not the first video) picked the aspect
    "caption_mode": "description",  # or "ai"
    "caption_prefix": "",
    "unload_after": True,
}


@dataclass
class Clip:
    file: str  # file name inside the dataset folder
    source_id: str
    start: float
    length: float
    label: str = ""  # the scene description it was found with
    caption: str = ""
    origin: str = "auto"  # "auto" or "manual"
    ok: bool = True
    check: str = ""
    peak_db: float = 0.0
    confidence: int = 0

    @classmethod
    def from_dict(cls, data: dict) -> "Clip":
        known = cls.__dataclass_fields__  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Source:
    id: str
    path: str
    info: Optional[VideoInfo] = None
    error: str = ""
    cuts: Optional[list[float]] = None
    cuts_stamp: str = ""
    scenes: list[Scene] = field(default_factory=list)
    scanned: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def missing(self) -> bool:
        return not Path(self.path).is_file()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "info": self.info.to_dict() if self.info else None,
            "error": self.error,
            "cuts": self.cuts,
            "cuts_stamp": self.cuts_stamp,
            "scenes": [scene.to_dict() for scene in self.scenes],
            "scanned": self.scanned,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Source":
        info = data.get("info")
        return cls(
            id=str(data["id"]),
            path=str(data["path"]),
            info=VideoInfo.from_dict(info) if isinstance(info, dict) else None,
            error=str(data.get("error") or ""),
            cuts=data.get("cuts"),
            cuts_stamp=str(data.get("cuts_stamp") or ""),
            scenes=[Scene.from_dict(s) for s in data.get("scenes") or []],
            scanned=dict(data.get("scanned") or {}),
        )


class Project:
    def __init__(self, dataset_dir: str | os.PathLike) -> None:
        self.dataset_dir = Path(dataset_dir).expanduser()
        self.sources: dict[str, Source] = {}
        self.clips: list[Clip] = []
        self.settings: dict = dict(DEFAULT_SETTINGS)
        self.lock = threading.RLock()
        self.load()

    # ---- paths -----------------------------------------------------------------------------

    @property
    def state_dir(self) -> Path:
        return self.dataset_dir / STATE_DIR

    @property
    def state_file(self) -> Path:
        return self.state_dir / "project.json"

    @property
    def has_state(self) -> bool:
        """True when this folder already holds a saved project."""
        return self.state_file.is_file()

    def clip_path(self, clip: Clip | str) -> Path:
        return self.dataset_dir / (clip if isinstance(clip, str) else clip.file)

    def clip_thumb(self, clip: Clip | str) -> Path:
        name = clip if isinstance(clip, str) else clip.file
        return self.state_dir / "thumbs" / (Path(name).stem + ".jpg")

    def source_thumb(self, source_id: str) -> Path:
        return self.state_dir / "thumbs" / f"src_{source_id}.jpg"

    def envelope_path(self, source_id: str) -> Path:
        return self.state_dir / "cache" / f"{source_id}.envelope.npz"

    def verdicts_path(self, source_id: str) -> Path:
        return self.state_dir / "cache" / f"{source_id}.verdicts.json"

    @property
    def canvas(self) -> tuple[int, int]:
        try:
            return h3rules.preset_canvas(str(self.settings.get("aspect")))
        except KeyError:
            return h3rules.preset_canvas("16:9")

    # ---- persistence -----------------------------------------------------------------------

    def load(self) -> None:
        with self.lock:
            self.sources, self.clips = {}, []
            self.settings = dict(DEFAULT_SETTINGS)
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                data = {}
            if isinstance(data, dict):
                for key, value in (data.get("settings") or {}).items():
                    if key in DEFAULT_SETTINGS:
                        self.settings[key] = value
                for item in data.get("sources") or []:
                    try:
                        source = Source.from_dict(item)
                    except (KeyError, TypeError, ValueError):
                        continue
                    self.sources[source.id] = source
                for item in data.get("clips") or []:
                    try:
                        self.clips.append(Clip.from_dict(item))
                    except (TypeError, ValueError):
                        continue
            self.reconcile()

    def save(self) -> None:
        with self.lock:
            data = {
                "version": 1,
                "settings": self.settings,
                "sources": [source.to_dict() for source in self.sources.values()],
                "clips": [asdict(clip) for clip in self.clips],
            }
            self.state_dir.mkdir(parents=True, exist_ok=True)
            temp = self.state_file.with_name(self.state_file.name + ".tmp")
            temp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(temp, self.state_file)

    def reconcile(self) -> None:
        """Match the record to the folder: forget clips deleted on disk, adopt ones not recorded,
        and pick up captions edited outside the app."""
        with self.lock:
            if not self.dataset_dir.is_dir():
                self.clips = []
                return
            on_disk = {
                p.name
                for p in self.dataset_dir.iterdir()
                if p.is_file() and p.suffix.lower() in h3rules.CLIP_EXTS and ".part." not in p.name
            }
            self.clips = [clip for clip in self.clips if clip.file in on_disk]
            known = {clip.file for clip in self.clips}
            for name in sorted(on_disk - known):
                parsed = _CLIP_NAME.match(name)
                if not parsed or parsed.group("source") not in self.sources:
                    continue  # not one of ours: leave it alone
                source = self.sources[parsed.group("source")]
                length = trim.source_seconds(source.info) if source.info else h3rules.EXPORT_SECONDS
                self.clips.append(
                    Clip(file=name, source_id=source.id, start=int(parsed.group("ms")) / 1000.0, length=length,
                         check="not checked yet")  # fmt: skip
                )
            for clip in self.clips:
                clip.caption = trim.read_caption(self.clip_path(clip))

    # ---- sources ---------------------------------------------------------------------------

    def add_source(self, path: str | os.PathLike) -> tuple[Source, bool]:
        """Register a video; returns (source, True if it was new)."""
        resolved = str(Path(path).expanduser().resolve())
        with self.lock:
            for source in self.sources.values():
                if source.path == resolved:
                    return source, False
            source = Source(id=trim.source_slug(resolved), path=resolved)
            self.sources[source.id] = source
            return source, True

    def adopt(self, other: "Project") -> None:
        """Start this folder with another project's videos, settings and analysis cache.

        Used when the output folder is pointed at a folder without a project of its own: the list
        of originals and the search settings follow the user there. Clips, matched scenes and the
        record of finished searches stay behind, because nothing has been cut into this folder yet.
        """
        with other.lock:
            settings = dict(other.settings)
            sources = [
                Source(id=s.id, path=s.path, info=s.info, error=s.error,
                       cuts=list(s.cuts) if s.cuts is not None else None, cuts_stamp=s.cuts_stamp)
                for s in other.sources.values()
            ]  # fmt: skip
        with self.lock:
            self.settings = settings
            for source in sources:
                if source.id in self.sources:
                    continue
                self.sources[source.id] = source
                for path_of in (Project.source_thumb, Project.envelope_path, Project.verdicts_path):
                    old, new = path_of(other, source.id), path_of(self, source.id)
                    try:
                        if old.is_file() and not new.exists():
                            new.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(old, new)
                    except OSError:
                        pass  # it is only a cache: the next search rebuilds what is missing
            self.reconcile()  # clips of these videos that already lie in the folder belong to them

    def remove_source(self, source_id: str, delete_clips: bool) -> None:
        with self.lock:
            if delete_clips:
                for clip in self.clips_of(source_id):
                    self.delete_clip(clip)
            else:
                self.clips = [clip for clip in self.clips if clip.source_id != source_id]
            self.sources.pop(source_id, None)
            for leftover in (self.source_thumb(source_id), self.envelope_path(source_id), self.verdicts_path(source_id)):
                _unlink(leftover)

    # ---- clips -----------------------------------------------------------------------------

    def clips_of(self, source_id: str) -> list[Clip]:
        with self.lock:
            return sorted((c for c in self.clips if c.source_id == source_id), key=lambda c: c.start)

    def find_clip(self, file: str) -> Optional[Clip]:
        with self.lock:
            return next((clip for clip in self.clips if clip.file == file), None)

    def add_clip(self, clip: Clip) -> None:
        with self.lock:
            self.clips = [c for c in self.clips if c.file != clip.file]
            self.clips.append(clip)

    def delete_clip(self, clip: Clip) -> None:
        """Remove a clip from the record and from disk (video, caption, thumbnail)."""
        with self.lock:
            self.clips = [c for c in self.clips if c.file != clip.file]
            path = self.clip_path(clip)
            for target in (path, trim.caption_path(path), self.clip_thumb(clip)):
                _unlink(target)

    def set_caption(self, clip: Clip, caption: str) -> None:
        with self.lock:
            clip.caption = caption.strip()
            trim.write_caption(self.clip_path(clip), clip.caption)

    def counts(self) -> tuple[int, int, int]:
        """(clips, clips that pass the trainer's checks, clips with a caption)."""
        with self.lock:
            return (
                len(self.clips),
                sum(1 for c in self.clips if c.ok),
                sum(1 for c in self.clips if c.caption.strip()),
            )

    # ---- analysis cache --------------------------------------------------------------------

    def load_envelope(self, source: Source) -> Optional[np.ndarray]:
        if source.info is None:
            return None
        try:
            with np.load(self.envelope_path(source.id), allow_pickle=False) as data:
                if str(data["stamp"]) == source.info.stamp:
                    return data["envelope"].astype(np.float32)
        except (OSError, KeyError, ValueError):
            pass
        return None

    def store_envelope(self, source: Source, envelope: np.ndarray) -> None:
        if source.info is None:
            return
        path = self.envelope_path(source.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(temp, envelope=envelope.astype(np.float32), stamp=np.array(source.info.stamp))
        os.replace(temp, path)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
