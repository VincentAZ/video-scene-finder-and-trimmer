"""LM Studio: list the models in its folder, load one, and ask it about video frames.

Listing joins two sources: a scan of the models folder (what is on disk) and ``lms ls --json``
(LM Studio's own index, which supplies the key used to load a model and whether it can see).
Inference goes through the local server's OpenAI-compatible endpoint.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

DEFAULT_URL = "http://localhost:1234"
DEFAULT_MODELS_DIR = str(Path.home() / ".lmstudio" / "models")
CONTEXT_LENGTH = 16384
LOAD_RETRY_PAUSE = 3.0  # seconds before a failed model load is tried once more

_SPLIT_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

Log = Optional[Callable[[str], None]]


class LMStudioError(RuntimeError):
    pass


class ServerDown(LMStudioError):
    pass


class ModelGone(LMStudioError):
    """The model was unloaded (by the user, a TTL, or another app) while we were using it."""


class LoadFailed(LMStudioError):
    """LM Studio could not load the chosen model; retrying on the next video would fail the same way."""


@dataclass
class ModelEntry:
    key: str  # what LM Studio loads it by; "" when LM Studio has not indexed the file
    rel_path: str  # publisher/repo/file.gguf under the models folder
    name: str
    publisher: str = ""
    size_bytes: int = 0
    vision: bool = False
    params: str = ""
    quant: str = ""
    can_disable_reasoning: bool = False
    loaded: bool = False

    @property
    def load_id(self) -> str:
        return self.key or self.rel_path

    def label(self) -> str:
        # "Gemma 4 12B" already says 12B; repeating it only pushes the size out of the box.
        params = "" if self.params and self.params.lower() in self.name.lower() else self.params
        bits = [b for b in (params, self.quant, _human_size(self.size_bytes)) if b]
        return f"{self.name}  ({' · '.join(bits)})" if bits else self.name


@dataclass
class Verdict:
    match: bool
    confidence: int
    seen: str = ""


def _human_size(size: int) -> str:
    if size <= 0:
        return ""
    gb = size / 1e9
    return f"{gb:.1f} GB" if gb >= 1 else f"{size / 1e6:.0f} MB"


def find_lms() -> Optional[str]:
    return shutil.which("lms") or next(
        (str(p) for p in [Path.home() / ".lmstudio" / "bin" / "lms"] if p.is_file()), None
    )


def scan_models_dir(models_dir: str | os.PathLike) -> list[ModelEntry]:
    """Every loadable weight file under publisher/repo/, flagged as vision when an mmproj sits beside it."""
    root = Path(models_dir).expanduser()
    entries: list[ModelEntry] = []
    if not root.is_dir():
        return entries
    for publisher in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for repo in sorted(p for p in publisher.iterdir() if p.is_dir() and not p.name.startswith(".")):
            try:
                files = sorted(f for f in repo.iterdir() if f.is_file() and f.suffix.lower() == ".gguf")
            except OSError:
                continue
            has_projector = any("mmproj" in f.name.lower() for f in files)
            weights = [f for f in files if "mmproj" not in f.name.lower()]
            for weight in weights:
                part = _SPLIT_PART.search(weight.name)
                if part and part.group(1) != "00001":
                    continue  # later shards belong to the entry of the first one
                if part:
                    stem = weight.name[: part.start()]
                    size = sum(f.stat().st_size for f in weights if f.name.startswith(stem + "-"))
                else:
                    size = weight.stat().st_size
                if size < 50_000_000:
                    continue  # stubs and broken downloads cannot be loaded
                entries.append(
                    ModelEntry(
                        key="",
                        rel_path=weight.relative_to(root).as_posix(),
                        name=weight.stem if not part else weight.name[: part.start()],
                        publisher=publisher.name,
                        size_bytes=size,
                        vision=has_projector,
                    )
                )
    return entries


def parse_verdict(text: str) -> Optional[Verdict]:
    """Read the classifier's JSON answer, tolerating code fences and stray prose."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    found = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if found:
        try:
            data = json.loads(found.group(0))
            if isinstance(data, dict) and "match" in data:
                match = data.get("match")
                if isinstance(match, str):
                    match = match.strip().lower() in {"true", "yes", "1"}
                try:
                    confidence = int(round(float(data.get("confidence", 50))))
                except (TypeError, ValueError):
                    confidence = 50
                if 0 < confidence <= 1 and isinstance(data.get("confidence"), float):
                    confidence = int(round(float(data["confidence"]) * 100))
                return Verdict(bool(match), max(0, min(100, confidence)), str(data.get("seen") or "").strip())
        except json.JSONDecodeError:
            pass
    loose = re.search(r'"?match"?\s*[:=]\s*"?(true|false|yes|no)', cleaned, flags=re.IGNORECASE)
    if loose:
        number = re.search(r'"?confidence"?\s*[:=]\s*"?(\d{1,3})', cleaned, flags=re.IGNORECASE)
        return Verdict(
            loose.group(1).lower() in {"true", "yes"},
            max(0, min(100, int(number.group(1)))) if number else 50,
        )
    return None


_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "seen": {"type": "string"},
        "match": {"type": "boolean"},
        "confidence": {"type": "integer"},
    },
    "required": ["seen", "match", "confidence"],
}

_CLASSIFY_SYSTEM = (
    "You label frames from videos for a training dataset. Judge only what is clearly visible in "
    "the image. Be strict: if the described scene is not clearly present, it is not a match."
)


def classify_prompt(description: str) -> str:
    return (
        f'Scene to find: "{description.strip()}"\n\n'
        "Does this video frame show that scene?\n"
        'Answer with JSON only: {"seen": "<what the frame shows, at most 8 words>", '
        '"match": true or false, "confidence": <0-100, how sure you are of your verdict>}'
    )


_CAPTION_SYSTEM = (
    "You write captions for a video-generation training dataset. Describe only what is visible. "
    "Plain, literal, present tense. No preamble, no quotes, no lists."
)


def caption_prompt(description: str, frames: int) -> str:
    hint = f' The clip was selected for showing: "{description.strip()}".' if description.strip() else ""
    return (
        f"These {frames} images are the start, middle and end of one continuous second of video.{hint}\n"
        "Write one caption of 25 to 60 words for the clip: the subject, what moves and how, the "
        "setting, the lighting, and the camera (angle, and motion if any). Output the caption only."
    )


class LMStudio:
    def __init__(self, base_url: str = DEFAULT_URL, models_dir: str = DEFAULT_MODELS_DIR) -> None:
        self.base_url = base_url.rstrip("/")
        self.models_dir = models_dir

    # ---- transport -------------------------------------------------------------------------

    def _request(self, method: str, path: str, body: Optional[dict] = None, timeout: float = 30) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            self.base_url + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            message = _error_message(exc.read()) or f"HTTP {exc.code}"
            lowered = message.lower()
            if "unloaded" in lowered or "not loaded" in lowered or "no model" in lowered or exc.code == 404:
                raise ModelGone(message) from None
            raise LMStudioError(message) from None
        except (urllib.error.URLError, ConnectionError) as exc:
            raise ServerDown(f"LM Studio's server is not reachable at {self.base_url}") from exc
        except TimeoutError as exc:
            raise LMStudioError(f"LM Studio did not answer within {timeout:.0f}s") from exc
        try:
            return json.loads(raw.decode("utf-8", "replace") or "{}")
        except json.JSONDecodeError as exc:
            raise LMStudioError("LM Studio returned an unreadable answer") from exc

    # ---- server ----------------------------------------------------------------------------

    def server_ok(self) -> bool:
        try:
            self._request("GET", "/v1/models", timeout=4)
            return True
        except LMStudioError:
            return False

    def start_server(self, wait: float = 25.0) -> bool:
        """Start the local server with the lms CLI (it launches LM Studio headless if needed)."""
        lms = find_lms()
        if not lms:
            return False
        try:
            subprocess.run([lms, "server", "start"], capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return False
        deadline = time.time() + wait
        while time.time() < deadline:
            if self.server_ok():
                return True
            time.sleep(0.5)
        return False

    def ensure_server(self) -> None:
        if not self.server_ok() and not self.start_server():
            raise ServerDown(
                f"LM Studio's server is not reachable at {self.base_url}. "
                "Open LM Studio and start the local server (Developer tab), or run: lms server start"
            )

    # ---- models ----------------------------------------------------------------------------

    def _rest_models(self) -> dict[str, dict]:
        try:
            data = self._request("GET", "/api/v1/models", timeout=8)
        except LMStudioError:
            return {}
        models = data.get("models") if isinstance(data, dict) else data
        return {m.get("key"): m for m in (models or []) if isinstance(m, dict) and m.get("key")}

    def _lms_index(self) -> list[dict]:
        lms = find_lms()
        if not lms:
            return []
        try:
            result = subprocess.run([lms, "ls", "--json"], capture_output=True, text=True, timeout=40)
            data = json.loads(result.stdout or "[]")
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
            return []
        return [m for m in data if isinstance(m, dict)] if isinstance(data, list) else []

    def list_models(self) -> list[ModelEntry]:
        """Models in the folder, vision-capable first, each with its LM Studio key when known."""
        on_disk = {entry.rel_path: entry for entry in scan_models_dir(self.models_dir)}
        rest = self._rest_models()
        for item in self._lms_index():
            if item.get("type") not in (None, "llm"):
                continue
            rel_path = str(item.get("path") or "")
            key = str(item.get("modelKey") or "")
            if not key:
                continue
            if (item.get("architecture") or "").lower() == "clip" or "mmproj" in rel_path.lower():
                continue  # a projector file LM Studio indexed as if it were a model
            entry = on_disk.get(rel_path)
            if entry is None:
                entry = ModelEntry(
                    key=key,
                    rel_path=rel_path or key,
                    name=Path(rel_path).stem if rel_path else key,
                    publisher=str(item.get("publisher") or ""),
                    size_bytes=int(item.get("sizeBytes") or 0),
                )
                on_disk[entry.rel_path] = entry
            entry.key = key
            entry.vision = bool(item.get("vision"))
            entry.params = str(item.get("paramsString") or "")
            entry.quant = str((item.get("quantization") or {}).get("name") or "")
            entry.name = str(item.get("displayName") or entry.name)
        for entry in on_disk.values():
            info = rest.get(entry.key) if entry.key else None
            if info:
                caps = info.get("capabilities") or {}
                entry.vision = bool(caps.get("vision", entry.vision))
                options = (caps.get("reasoning") or {}).get("allowed_options") or []
                entry.can_disable_reasoning = "off" in options
                entry.loaded = bool(info.get("loaded_instances"))
        return sorted(on_disk.values(), key=lambda e: (not e.vision, e.name.lower(), e.quant.lower()))

    def loaded_instance(self, key: str) -> Optional[str]:
        info = self._rest_models().get(key)
        instances = (info or {}).get("loaded_instances") or []
        return str(instances[0].get("id")) if instances else None

    def load(self, entry: ModelEntry, context_length: int = CONTEXT_LENGTH) -> str:
        """Load the model (minutes for a big one) and return the instance id to address it by."""
        body = {"model": entry.load_id, "context_length": context_length}
        try:
            data = self._request("POST", "/api/v1/models/load", body, timeout=1200)
        except ModelGone as exc:
            raise LMStudioError(f"LM Studio could not find the model {entry.load_id}: {exc}") from None
        instance = data.get("instance_id") or data.get("id")
        if not instance:
            raise LMStudioError(f"LM Studio did not confirm loading {entry.name}")
        return str(instance)

    def unload(self, instance_id: str) -> None:
        try:
            self._request("POST", "/api/v1/models/unload", {"instance_id": instance_id}, timeout=120)
        except LMStudioError:
            pass

    # ---- inference -------------------------------------------------------------------------

    def chat(
        self,
        model: str,
        system: str,
        text: str,
        images: list[bytes],
        *,
        max_tokens: int,
        schema: Optional[dict] = None,
        no_reasoning: bool = False,
        timeout: float = 240,
    ) -> tuple[str, bool]:
        """One vision turn. Returns (answer text, True when the budget went to hidden reasoning)."""
        content: list[dict] = [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")},
            }
            for image in images
        ]
        content.append({"type": "text", "text": text})
        body: dict = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        }
        if schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        if no_reasoning:
            body["reasoning_effort"] = "none"
        data = self._request("POST", "/v1/chat/completions", body, timeout=timeout)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise LMStudioError(_error_message(json.dumps(data).encode()) or "empty answer from the model") from None
        answer = str(message.get("content") or "").strip()
        reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
        return answer, (not answer and bool(reasoning))


def _error_message(raw: bytes) -> str:
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except (json.JSONDecodeError, AttributeError):
        return raw.decode("utf-8", "replace").strip()[:300] if raw else ""
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error) if error else ""


class VisionSession:
    """One loaded vision model, shared by the scan's worker threads.

    Reloads the model if something else unloads it mid-scan, and falls back gracefully when a
    model ignores the structured-output or no-reasoning requests.
    """

    def __init__(self, client: LMStudio, entry: ModelEntry, log: Log = None) -> None:
        self.client = client
        self.entry = entry
        self.log = log or (lambda _message: None)
        self.instance: Optional[str] = None
        self.loaded_by_us = False
        self._lock = threading.Lock()
        self._generation = 0
        self._no_reasoning = entry.can_disable_reasoning
        self._use_schema = True
        self._roomy = False  # the model reasons regardless: give it a large token budget
        self._load_error: Optional[LoadFailed] = None  # a load that failed twice is not tried again

    def open(self) -> None:
        """Load the model now. Optional: the first question loads it on demand, so a search that
        never needs the model (a silent video, cached answers) never loads it."""
        if self.instance is None:
            with self._lock:
                if self.instance is None:
                    self.client.ensure_server()
                    self._load_locked()

    def _load_locked(self) -> None:
        if self._load_error is not None:
            raise self._load_error
        for attempt in range(2):
            existing = self.client.loaded_instance(self.entry.key) if self.entry.key else None
            if existing:
                self.instance = existing
                self.log(f"Using {self.entry.name}, already loaded in LM Studio.")
                break
            self.log(f"Loading {self.entry.name} in LM Studio…")
            started = time.time()
            try:
                self.instance = self.client.load(self.entry)
            except ServerDown:
                raise
            except LMStudioError as exc:
                # LM Studio sometimes aborts a load when another app loads or unloads a model at the
                # same moment; that is worth one more try. A model it cannot find is not.
                if attempt == 0 and "could not find" not in str(exc).lower():
                    self.log(f"LM Studio stopped loading the model ({exc}); trying once more.")
                    time.sleep(LOAD_RETRY_PAUSE)
                    continue
                self._load_error = LoadFailed(f"LM Studio could not load {self.entry.name}: {exc}")
                raise self._load_error from None
            self.loaded_by_us = True
            self.log(f"Model loaded in {time.time() - started:.0f}s.")
            break
        self._generation += 1

    def close(self, unload: bool) -> None:
        if unload and self.loaded_by_us and self.instance:
            self.log(f"Unloading {self.entry.name}.")
            self.client.unload(self.instance)
        self.instance = None

    def _ask(self, system: str, text: str, images: list[bytes], max_tokens: int, schema: Optional[dict]) -> str:
        self.open()
        last_error: Optional[Exception] = None
        for _attempt in range(4):
            generation = self._generation
            try:
                answer, starved = self.client.chat(
                    self.instance or self.entry.load_id,
                    system,
                    text,
                    images,
                    max_tokens=max(max_tokens, 2500) if self._roomy else max_tokens,
                    schema=schema if self._use_schema else None,
                    no_reasoning=self._no_reasoning,
                )
            except ModelGone as exc:
                last_error = exc
                with self._lock:
                    if generation == self._generation:  # nobody reloaded while we waited
                        self.log("The model was unloaded in LM Studio; loading it again.")
                        self._load_locked()
                continue
            except (ServerDown, LoadFailed):
                raise
            except LMStudioError as exc:
                last_error = exc
                lowered = str(exc).lower()
                if self._no_reasoning and "reasoning" in lowered:
                    self._no_reasoning = False
                    continue
                if self._use_schema and schema is not None and (
                    "response_format" in lowered or "schema" in lowered or "grammar" in lowered
                ):
                    self._use_schema = False
                    continue
                raise
            if starved and not self._roomy:
                self._roomy = True
                continue
            return answer
        raise LMStudioError(str(last_error) if last_error else "the model gave no answer")

    def classify(self, image: bytes, description: str) -> Verdict:
        answer = self._ask(_CLASSIFY_SYSTEM, classify_prompt(description), [image], 120, _VERDICT_SCHEMA)
        verdict = parse_verdict(answer)
        if verdict is None:
            # One unparseable answer should not sink a scan: count the frame as no match.
            return Verdict(False, 0, "unreadable answer: " + answer[:60])
        return verdict

    def caption(self, images: list[bytes], description: str) -> str:
        answer = self._ask(_CAPTION_SYSTEM, caption_prompt(description, len(images)), images, 220, None)
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
        answer = re.sub(r"^(caption|here is.*?)[:\-]\s*", "", answer, flags=re.IGNORECASE).strip()
        return " ".join(answer.strip("\"'` \n").split())
