"""Run the find-and-trim pipeline without the GUI (used to test it end to end).

    python tools/headless_scan.py --dataset DIR --model "name or key fragment" \
        --description "people in a park" video1.mp4 [video2.mp4 ...]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scenetrim import pipeline  # noqa: E402
from scenetrim.lmstudio import LMStudio, VisionSession  # noqa: E402
from scenetrim.media import CancelToken  # noqa: E402
from scenetrim.project import Project  # noqa: E402


class PrintEvents(pipeline.Events):
    def __init__(self) -> None:
        self.last = ""

    def log(self, message: str) -> None:
        print(message, flush=True)

    def stage(self, source_id: str, text: str, fraction: float) -> None:
        head = text.split(" ")[0] + f" {int(fraction * 10) * 10}%"
        if head != self.last:
            self.last = head
            print(f"    [{fraction * 100:3.0f}%] {text}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True, help="part of the model's name, key or path")
    parser.add_argument("--description", required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--min-confidence", type=int, default=70)
    parser.add_argument("--max-per-scene", type=int, default=0)
    parser.add_argument("--aspect", default="")
    parser.add_argument("--captions", choices=["description", "ai"], default="description")
    parser.add_argument("--keep-loaded", action="store_true")
    args = parser.parse_args()

    project = Project(args.dataset)
    client = LMStudio()
    needle = args.model.lower()
    matches = [m for m in client.list_models() if m.vision and needle in f"{m.name} {m.key} {m.rel_path}".lower()]
    if not matches:
        print(f"No vision model matches {args.model!r}", file=sys.stderr)
        return 2
    entry = matches[0]
    project.settings.update(description=args.description, interval=args.interval,
                            min_confidence=args.min_confidence, max_per_scene=args.max_per_scene,
                            caption_mode=args.captions)
    if args.aspect:
        project.settings["aspect"] = args.aspect
    options = pipeline.ScanOptions.from_settings(project.settings)
    events = PrintEvents()
    session = VisionSession(client, entry, events.log)
    session.open()
    cancel = CancelToken()
    try:
        for video in args.videos:
            source, _ = project.add_source(video)
            pipeline.probe_source(project, source)
            started = time.time()
            result = pipeline.scan_source(project, source, session, options, cancel, events)
            print(f"== {source.name}: {result.scenes} scenes, {result.clips} clips, "
                  f"{result.rejected} rejected, {time.time() - started:.0f}s. {result.note}")
    finally:
        project.save()
        session.close(unload=not args.keep_loaded)
    total, ok, captioned = project.counts()
    print(f"Dataset {project.dataset_dir}: {total} clips, {ok} pass the checks, {captioned} captioned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
