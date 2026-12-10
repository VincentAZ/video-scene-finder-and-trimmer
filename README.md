<p align="center">
  <img src="scenetrim/assets/icon.svg" width="96" alt="">
</p>

<h1 align="center">Scene Finder &amp; Trimmer</h1>

<p align="center">
  <b>Describe a scene. Get training clips.</b><br>
  Point it at your videos, type <i>“people in a park”</i>, and a vision model on your own computer finds
  every matching moment and cuts it into clips that Unsloth's MiniMax‑H3 video trainer accepts as they are.
</p>

<p align="center">
  <img src="docs/screenshot.png" alt="The app window. Left: the original video with its thumbnail and clip count. Centre: the video player paused on a matching frame with a dashed frame showing the training crop, a timeline with green matched scenes and blue trimmed clips, and a grid of the trimmed clips below. Right: the scene description, the vision model, the search settings and a log of the model's answers.">
</p>
<p align="center"><sub>Searching the <a href="https://durian.blender.org/">Sintel</a> trailer for “a girl with short red hair”. Green on the timeline is what the model matched, blue is what was cut.</sub></p>

## What it does

- **Finds scenes from a sentence.** A vision model from your LM Studio models folder looks at the video
  shot by shot and says where your description fits. Nothing is uploaded anywhere.
- **Cuts clips the trainer takes as they are.** Every clip is 23 frames at 24 fps, already cropped to the
  canvas Unsloth trains on, with sound all the way through. After writing it, the app re-runs Unsloth's own
  acceptance tests on it, so a clip that would be refused shows up red here instead of failing a training run.
- **Never crosses a cut.** The video is split at its hard cuts first, so a clip never jumps between two shots.
- **Skips silence.** Unsloth refuses silent clips; quiet stretches are skipped before they are cut.
- **Shows every original and every clip cut from it.** Pick a video to see its timeline and its clips. Loop
  a clip, delete the bad ones, fix a caption, or cut one by hand from any frame with <kbd>C</kbd>.
- **Writes captions.** A `.txt` beside each clip: your description, or a caption the model writes per clip,
  with an optional trigger word in front.
- **Runs unattended.** Press **All videos** and walk away: the computer is kept awake, a video that fails is
  skipped and marked, and if LM Studio's server stops it is started again once.
- **Picks up where it stopped.** If a run is stopped, the app is closed or it crashes, pressing **All videos**
  again carries on with the videos that are left. The model's answers are cached, so repeating a search with a
  different confidence or clip limit reuses what the model already said.

## Requirements

- **Linux.** Developed and tested on Ubuntu 26.04 with GNOME 50 on Wayland.
- **Python 3.12 or newer** with `venv` (`sudo apt install python3-venv`).
- **ffmpeg and ffprobe** on the `PATH` (`sudo apt install ffmpeg`).
- **[LM Studio](https://lmstudio.ai)** with at least one **vision** model downloaded, meaning a model that
  has an `mmproj` file beside it. The app starts LM Studio's local server itself if it is not running.
- A GPU that can run the model you choose.
- [Unsloth Studio](https://unsloth.ai) to train with the clips (not needed to make them).

## Install

```bash
git clone https://github.com/VincentAZ/video-scene-finder-and-trimmer.git
cd video-scene-finder-and-trimmer
./run.sh
```

The first run creates a Python environment in `.venv` and installs PySide6 (Qt), PyAV and NumPy into it.
Nothing is installed system-wide and `sudo` is not needed.

To start it from the app grid, the desktop or the dock:

```bash
./install-launcher.sh                    # app grid only
./install-launcher.sh --desktop --dock   # also an icon on the desktop and a pin in the dock
./install-launcher.sh --remove           # take all of them away again
```

## Using it

1. **Output folder** (top bar). Where clips and captions are written. Type or paste any path and press
   <kbd>Enter</kbd> (it is created if needed), or use **Browse…**. Defaults to `~/Videos/minimax-h3-clips`; use
   one folder per training run. A new folder starts with your current videos and settings; a folder that
   already holds clips from this app opens as it was left.
2. **Add videos** or **Add folder**, or drop files on the window. Originals are only ever read.
3. **Scene description.** Say what should be on screen: *a red-haired girl*, *people in a park*,
   *a dog running on a beach*. Concrete, visible things work best.
4. **Vision model.** Every model in the LM Studio models folder is listed. Text-only models are greyed
   out because they cannot look at frames.
5. **Find & trim** the selected video, or **All videos**. Watch the log to see what the model answers, or
   leave it running and come back later.
6. **Review.** Click an original on the left: green on the timeline is a matched scene, blue a clip, and the
   grid shows the clips. Click a clip to loop it, press <kbd>Delete</kbd> to send it to the trash, edit its
   caption underneath, or scrub to any frame and press **Clip from here** (<kbd>C</kbd>).
7. **Train.** Point Unsloth Studio's MiniMax-H3 trainer at the output folder.

<p align="center">
  <img src="docs/screenshot-clip.png" alt="A trimmed clip selected in the grid and looping in the player at frame 21 of 23, with a note that Unsloth trains the first 22 frames. Its position is highlighted on the timeline, the line above the caption says it passes Unsloth's checks (22 of 22 frames at 24 fps, 1344×768, 0.925 s of audio), and the caption box holds a paragraph the model wrote about the clip.">
</p>
<p align="center"><sub>A clip selected for review: it loops in the player, its place in the original is marked on the timeline,
the line above the caption shows the result of Unsloth's checks, and <b>AI caption</b> has written its caption.</sub></p>

| Key | Action |
| --- | --- |
| <kbd>Space</kbd> | Play / pause |
| <kbd>←</kbd> <kbd>→</kbd> | One frame back / forward |
| <kbd>C</kbd> | Cut a clip starting at the current frame |
| <kbd>Delete</kbd> | Move the selected clips to the trash |
| <kbd>Ctrl</kbd>+<kbd>O</kbd> | Add videos |

### Settings

| Setting | Default | What it does |
| --- | --- | --- |
| Check a frame every | 1.0 s | How often a frame is shown to the model. Smaller catches brief moments; larger is faster. |
| Minimum confidence | 70 % | A frame counts as a match only when the model is at least this sure. |
| Clips per scene | All | A scene becomes back-to-back clips, because only the first 0.92 s of each one trains. Set a number to keep that many, spread evenly across the scene. |
| Gap between clips | 0 s | Leave this much of the scene unused between clips, for more variety and fewer near-duplicates. |
| Clip shape | from the first video | The training canvas, one per dataset folder: 16:9 → 1344×768, 9:16 → 768×1344, 1:1 → 768×768, 4:3, 3:4, 3:2, 2:3, 21:9 → 1536×672. |
| Skip sound below | −60 dB | Stretches whose sound never gets louder than this are skipped. Unsloth itself refuses clips below −80 dB. |
| Captions | Scene description | Use the description as every caption, or have the model write one per clip. |
| Caption prefix | empty | Put in front of every caption, such as a trigger word. |
| Unload the model when finished | on | Frees the GPU memory afterwards, but only if this app loaded the model. |

## How each clip meets Unsloth's rules

The numbers come from the MiniMax-H3 clip loader in Unsloth Studio 2026.11.11
(`studio/backend/core/training/diffusion_h3_clips.py`). [`scenetrim/h3rules.py`](scenetrim/h3rules.py)
mirrors them, and every clip is checked against them again after it is written.

| What the trainer does | What the app writes |
| --- | --- |
| Resamples to 24 fps and trains only the first **22 frames** (0.92 s) | Clips of exactly **23 frames** at 24 fps. A long scene becomes many back-to-back clips instead of one long clip whose tail would never be trained. |
| Reads **0.925 s** of 32 kHz audio and refuses a clip with no audio track, audio that ends early, or audio below −80 dBFS | The 23rd frame gives the soundtrack room to cover that whole window. Videos without sound are refused up front, and quiet stretches are skipped. |
| Cover-crops every clip onto **one canvas** with a 768 px short edge, taken from the **first** clip | Clips are written at exactly that canvas (16:9 gives 1344×768), so every clip has the same shape and what you see is what trains. The dashed frame on the player shows the crop. |
| Warns about clips longer than 1.05 × 0.92 s | 23 frames is 0.958 s, under that limit. |
| Reads a caption from a `.txt` beside each clip | Writes one for every clip. |
| Reads clips from the top level of one folder | Keeps the dataset folder flat. The app's own state lives in a hidden `.scenetrim` folder that Unsloth ignores. |

> **Why 23 frames and not 22?** Unsloth reads a little more audio (0.925 s) than 22 frames last
> (0.917 s). The extra frame makes sure the sound covers the whole window. It is never trained on.

Sources that are already close to 24 fps (23.976, 24, 25) are retimed frame for frame. Others are
converted to 24 fps, which drops or repeats frames the same way Unsloth's loader would. Interlaced video is
deinterlaced, HDR is tone-mapped, and non-square pixels are corrected before cropping.

## How scenes are found

```mermaid
flowchart LR
    A[Original video] --> B[Find hard cuts<br>and measure loudness]
    B --> C[Show the model a frame<br>every N seconds, per shot]
    C --> D{Does it match<br>the description?}
    D -- runs of yes --> E[Scenes, edges<br>tightened to 0.25 s]
    E --> F[Lay 23-frame clips<br>inside each scene,<br>skipping quiet parts]
    F --> G[Export, crop<br>and encode]
    G --> H[Re-check against<br>Unsloth's rules]
    H --> I[Write the caption]
```

1. One fast ffmpeg pass finds the hard cuts and measures loudness. Both are cached per video.
2. Inside each shot, a frame is shown to the model every *Check a frame every* seconds, cropped the way the
   trainer will crop it. The model answers match or no match, with a confidence and a few words on what it
   sees (shown in the log). Four frames are asked about at a time.
3. Runs of matching frames become scenes. Each edge inside a shot is narrowed down by bisection to 0.25 s;
   edges at a cut stay at the cut.
4. Clip windows are laid inside each scene, two frames clear of any cut, skipping quiet stretches, and then
   exported as H.264 + AAC. Each one is checked and captioned.

Only hard cuts are detected. A slow dissolve between two shots is treated as one shot, so a clip can
straddle it.

## Choosing a model

Any model LM Studio can load with a vision projector should work. Larger models are more accurate and slower.
So far it has been tested with two: Gemma 4 E4B Instruct Ultra Uncensored Heretic (7.5B, an uncensored
community version of Google's Gemma 4 E4B, not the original) and PromptEnhancer 32B. With the 7.5B model, a
test search for “a dog” in a 2½-minute video gave 50 clips, of which 48 were right; the timeline view and
<kbd>Delete</kbd> exist for the other two. Models that reason before answering are asked not to, when LM
Studio allows it.

For a sense of speed: the search in the screenshots used PromptEnhancer 32B on an NVIDIA RTX PRO 6000 that
was busy with other work at the same time. The 52-second trailer took 55 seconds, including loading the
model, with 84 frames checked. Running it again from the cached answers took 2 seconds. A smaller model or a
longer interval between checked frames is faster; a shorter interval catches briefer moments.

If something else unloads the model halfway through a search (another app, or choosing a different model in
LM Studio's chat window), the app loads it again and carries on.

## The output folder

```text
~/Videos/minimax-h3-clips/
├── sintel-trailer-e861_00022083.mp4     23 frames, 24 fps, 1344×768, H.264 + AAC
├── sintel-trailer-e861_00022083.txt     its caption
├── …
└── .scenetrim/                          the app's own state; Unsloth ignores it
    ├── project.json                     videos, scenes, clips and settings
    ├── thumbs/
    └── cache/                           cuts, loudness and the model's answers
```

Clip names are the original's name, a short id, and the start time in milliseconds. Deleting a clip in your
file manager is fine: the app notices the next time its window is focused.

## Without the window

`tools/headless_scan.py` runs the same find-and-trim pipeline from a terminal:

```bash
.venv/bin/python tools/headless_scan.py --dataset ~/Videos/minimax-h3-clips \
    --model "gemma-4" --description "people in a park" video1.mp4 video2.mp4
```

## Development

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests          # makes small test videos with ffmpeg; no GPU or model needed
```

| File | Responsibility |
| --- | --- |
| `scenetrim/h3rules.py` | Unsloth's MiniMax-H3 rules and the per-clip acceptance check |
| `scenetrim/media.py` | ffprobe, frame grabs, cut detection, loudness envelope |
| `scenetrim/detect.py` | Sampling shots, asking the model, turning answers into scenes |
| `scenetrim/trim.py` | Laying clip windows inside scenes and exporting them |
| `scenetrim/lmstudio.py` | The models folder, LM Studio's server, loading and asking a vision model |
| `scenetrim/pipeline.py` | One video from analysis to captioned clips |
| `scenetrim/project.py` | The output folder and its saved state |
| `scenetrim/awake.py` | Keeps the computer awake during a search |
| `scenetrim/ui/` | The PySide6 window: player, timeline, lists, workers |

## Status

New and working, built for one person's MiniMax-H3 training runs. Used on Ubuntu 26.04, GNOME 50 on
Wayland, Python 3.14, ffmpeg 8 and an NVIDIA GPU (the tests also pass on Python 3.12), with clips verified
by Unsloth Studio 2026.11.11's own clip loader. Other distributions and desktops should work but are untested. If a later Unsloth release changes
the rules, `scenetrim/h3rules.py` is the one file to update. Bug reports are welcome.

## Credits and license

[MIT](LICENSE). PySide6 (LGPL-3.0), PyAV, NumPy and ffmpeg are used as separate components under their own
licenses.

Screenshots show the *Sintel* trailer, © copyright Blender Foundation | [durian.blender.org](https://durian.blender.org),
licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), cropped to 16:9 for the demo.

Not affiliated with Unsloth, LM Studio or MiniMax.
