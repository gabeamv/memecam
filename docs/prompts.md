# AI Prompt Log

[← Back to documentation index](README.md)

Every prompt given to the AI coding assistant (Claude Code) while building this
project, in order. Prompts are quoted **exactly as written**, typos included.
The "Outcome" line summarizes what the assistant did in response.

New prompts are appended at the end of this file.

---

### Session 1: 2026-12-14

**1.**
> I'm building MemeCam: a webcam app that detects face/hand/body gestures and shows a matching meme. I'm using this project to learn, so explain each piece as you build it, in stages.
> Stack: Python 3.11+, OpenCV, MediaPipe (face/hand/pose landmarks), NumPy. Stage 1 is rule-based gestures; stage 2 is a small scikit-learn or PyTorch classifier trained on my own examples. Memes in a memes/ folder with a JSON gesture-to-image map. venv or uv, pytest.
> Repo: github.com/gabeamv/memecam (public). First, create a CLAUDE.md with this plan and a README, then start stage 1: webcam on screen with landmarks drawn.

*Outcome:* Inspected the repo and the environment, created `.venv`, and
installed the dependencies. Found that the installed MediaPipe (1.4.0) has no
legacy `mp.solutions` API.

**2.**
> what is mp.solutions

*Outcome:* Explained the legacy `mp.solutions` API compared with the newer
Tasks API, and recommended the Tasks API.

**3.**
> what is tasks?

*Outcome:* Explained MediaPipe Tasks: `.task` model files, options objects,
result objects, the three running modes (`IMAGE`, `VIDEO`, `LIVE_STREAM`), and
face blendshapes. Chose `VIDEO` mode.

**4.**
> go ahead with claude.md and the readme, i just wanna see your high level plan for webcam viewer

*Outcome:* Created `CLAUDE.md` and `README.md`. Presented the viewer plan:
download script, `camera.py`, `detector.py`, `drawing.py`, `app.py`, tests.

**5.**
> go ahead, start with the download script

*Outcome:* Created `scripts/download_models.py` (pinned versions, atomic
writes, skips existing files) and added `models/` to `.gitignore`. Verified
that all three models download and load.

**6.**
> go ahead with camera.py

*Outcome:* Created `memecam/camera.py` (`Camera` context manager,
`CameraError`, mirroring, resolution read-back, preview mode).

**7.**
> go ahead with detector.py

*Outcome:* Created `memecam/detector.py` (`Detections` types, conversion
helpers, `Detector` in VIDEO mode, strictly increasing timestamps, native
stderr silencing, warm-up), `pyproject.toml` and `tests/test_detector.py`.

**8.**
> go ahead with drawing.py

*Outcome:* Created `memecam/drawing.py` (connection tables, `to_pixels`,
face/hand/pose drawing, visibility filter) and `tests/test_drawing.py`.
Checked the skeleton topology visually.

**9.**
> go ahead with app.py

*Outcome:* Created `memecam/app.py` (main loop, `Overlays` toggles,
`FpsCounter` EMA, on-screen text, argparse) and `tests/test_app.py`. A visual
check caught and fixed a text-outline alignment bug.

**10.**
> what is the command to run it?

*Outcome:* Gave the run commands (`python -m memecam.app`, with and without
activating the venv) and the options.

**11.**
> its been saying loading models for a while

*Outcome:* Found that the models loaded in 0.16 s and the stall was in opening
the camera. OpenCV's default MSMF backend gave no result within 45 s;
DirectShow opened the camera in 0.5 s. Made DirectShow the default on Windows
and split the startup messages.

**12.**
> Would this be considered a beginner project?

*Outcome:* Assessed it as beginner-to-intermediate: stage 1 is approachable,
stage 2 is intermediate ML.

**13.**
> how does it work

*Outcome:* Explained the per-frame pipeline and MediaPipe's detect-then-track
design.

**14.**
> i am currently taking a masters of computer science. write me documentation specs that explain this whole project at my level. Please write it cleanly in .md files. Create a directory for documentation.
>
> Documentation should be organized as follows in the .md:
>
> Project Title
> Purpose and Goal
>
> \*below here should contain links to sections of documentation, each in their own .md file\*
> - steps on how it works and how users should use this, features
> - tech stack
> - overall architecture of the system
> - essential concepts applied (such as machine learning concepts
> - all prompts used to prompt ai to make this project
>
> Also, whenever this project is updated, code is changed, etc., update the documentation as well to match what the code is.

*Outcome:* Created `docs/` with this index structure (`README.md`,
`usage.md`, `tech-stack.md`, `architecture.md`, `concepts.md`, `prompts.md`).
Added a rule to `CLAUDE.md` that the docs and this log must be updated with
every change.

**15.**
> what would be a really good descriptive enough commit statement for this

*Outcome:* Suggested a commit message covering the stage 1 landmark viewer,
the tests and the documentation.

**16.**
> does this work for all both macos and windows

*Outcome:* Reviewed the code for cross-platform issues. Tested only on
Windows; listed the macOS camera-permission step and two untested risks.
Added a platform-support section to `docs/usage.md`.
