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

**17.**
> let me clarify one  thing. the plan for this project is so that you are able to be trained on multiple memes/gifs/images, and whatever hand gesture or face the user makes, a meme would go over the user's face or body depending on the face or gesture?

*Answers to the assistant's follow-up questions:* matching: "i like the
solution for "learn from memes, but could this also work for
cartoons/drawings"?"; display: "Over face/body".

*Outcome:* Explained that MediaPipe detects landmarks reliably only on
photo-like images. Proposed a revised plan: automatic landmark extraction from
each meme, an "act it out" fallback for cartoons, nearest-neighbour matching,
and an overlay anchored to the face, hand or body. Awaiting confirmation
before changing CLAUDE.md and the docs.

**18.**
> yes go with that plan, update the docs

*Outcome:* Replaced the rule-based plan with similarity matching across
`CLAUDE.md`, the root `README.md` and every `docs/` page: a new pipeline
diagram, a library-building diagram, planned modules and a `memes.json`
sketch, new design decisions, and new concepts (domain gap, similarity
transforms, alpha compositing, feature invariance, one-shot nearest-neighbour
matching).

**19.**
> is there like some large repository of memes that i can pull from/download

**20.** *(after interrupting the assistant's check of the Imgflip API)*
> curl -s --max-time 15 https://api.imgflip.com/get_memes | python -c "import json,sys; d=json.load(sys.stdin); m=d['data']['memes']; print(d['success'], len(m)); [print(x['name'], x['url']) for x in m[:8]]"
>
> go ahead and do this. i interrupted you

*Outcome:* Confirmed the Imgflip API returns the top 100 blank meme
templates with no API key. Listed the meme sources, the multi-panel problem,
and the copyright issue of committing images to a public repo.

**21.**
> pick 10-15 good ones first and write the script. i don't mind about copyright

*Outcome:* Picked 14 Imgflip templates (10 photo, 4 cartoon or puppet) and
wrote `scripts/download_memes.py`. Fixed an HTTP 403 by sending a generic
User-Agent. Meme images are gitignored to keep the repo small. A MediaPipe
check on the images found three surprises (Harold: no face; Absolute Cinema:
no hands; Monkey Puppet: a face), recorded in `docs/usage.md`.

**22.**
> go ahead with library.py

*Outcome:* Added `Detector(mode="image")` and `memecam/library.py`
(`memes.json` settings, `references/<id>.json` data, incremental build,
status table, `--preview`) with 21 tests. Confirmed OpenCV reads GIFs, so
Pillow isn't needed. Two bugs found by running the build: nothing-detected
memes were re-detected on every run (fixed by saving empty references), and
Hide the Pain Harold and Monkey Puppet are two-panel images (fixed by adding a
`crop` setting). 10 of 14 memes are ready.

**23.**
> what are you  trying to do right now

*Outcome:* Explained that the rejected command was a read-only final check
(tests, `git status`, gitignore rules) after the library step.

**24.**
> do the last check you needed to do

*Outcome:* Ran the check: 37 tests pass; meme images, `memes/preview/` and
`models/` are ignored; `memes/memes.json` and the 14 reference files would be
committed, and no images would be.

**25.**
> is the app ready to be used

*Outcome:* Explained that it isn't yet: the viewer and meme library work, but
matching and the overlay (steps 3–4) aren't built, so no meme appears.

**26.**
> so far it works the same

*Outcome:* Confirmed this is expected: the library step changed no app code
(only `Detector` gained an opt-in `mode="image"`), so the viewer behaves as
before.

**27.**
> so after stage 1, what work did you do?

*Outcome:* Clarified that stage 1 isn't finished (steps 1–2 of 5 are done)
and summarized the work since step 1: the revised plan, the meme downloader,
the meme library, and documentation.

**28.**
> preview me the git commit

*Outcome:* Showed the proposed commit message for the library step.

**29.**
> go ahead and commit it

*Outcome:* Committed the library step (code, starter-meme script, tests,
references, docs) with the previewed message.

### Session 2: 2026-12-15

**30.**
> repeat what the next stages are

*Outcome:* Listed the remaining work: stage 1 steps 3–5 (matching, overlay,
act-it-out), then stage 2 (learned matching).

**31.**
> continue with step 3

*Outcome:* Inspected the stored references (all 10 photo memes have a face;
5 have a hand; no hips visible; image size not recorded) and proposed the
plan for matching: record image size, mirror-invariant features, per-part
distances, EMA smoothing, an on-screen match readout for tuning.

**32.**
> go ahead with step 3

*Outcome:* Built matching:
- `Detections.image_size` (references rebuilt with it).
- `features.py`: aspect-corrected, translation- and scale-normalized hand
  and body points, and blendshapes for the face.
- `matcher.py`: mirror-invariant comparison, per-part scales measured from
  the library, threshold, EMA smoothing, hysteresis, and
  `python -m memecam.matcher`.
- App: a match line and an `m` scores panel.
- 34 new tests (71 total).

A real-data check (each meme flipped and matched against the library) found
an extra-part bias: Leo Cheers lost to a face-only meme. It was fixed with
an `EXTRA_PART` penalty, after which 10 of 10 memes match themselves.

**33.**
> what steps next

*Outcome:* Listed the next steps: try matching live and tune the threshold,
commit step 3, then step 4 (overlay), step 5 (act-it-out), stage 2.

**34.**
> what steps next

*Outcome:* Interrupted before answering.

**35.**
> commit step 3

*Outcome:* Committed step 3 (matching). `AGENTS.md` was left out, pending a
decision.

**36.**
> is there a commit message

*Outcome:* Showed the full message of commit `34136c7`.

**37.**
> go with the push

*Outcome:* Pushed `dc3b641` and `34136c7` to `origin/main`.

**38.**
> go ahead with step 4

*Outcome:* Built the overlay (`memecam/overlay.py`):
- The meme's anchor region is cut out and fitted onto yours by a
  closed-form least-squares similarity transform on rigid points.
- A feathered-oval alpha mask softens the edges, and an EMA on the matrix
  calms jitter.
- Mirrored matches flip the cutout and swap point labels.
- GIFs play animated via `cv2.imreadanimation`.
- The app has an `o` toggle, and the meme is drawn above the landmarks.

Checked on real photos:
- A contact sheet of memes drawn onto other memes' faces.
- A known-warp test: 0.3–1.1 px mean error over 8 memes.

17 new tests (88 total). Drawing costs 1.7 ms per frame.

**39.**
> commit and push step 4

*Outcome:* Committed step 4 (overlay) and pushed it to `origin/main`.
`AGENTS.md` was left out, pending a decision.

**40.**
> theres one thing i would like to alter. the meme appears too early on the camera. i would like it so that i would be able to hold the pose for 1.5 - 2s seconds to see my real face, then the meme comes up.

*Outcome:* Added a hold timer (`HoldTimer` in `app.py`). The meme is drawn
only after the same match has been held for 1.5 s (`--hold` to change it).
Until then a progress bar and `hold...` show. It restarts on a new meme or a
lost match, but not on a mirror flip. 6 new tests (94 total).

**41.**
> commit and push it

*Outcome:* Committed the hold timer and pushed it to `origin/main`.

**42.**
> go ahead with step 5

*Outcome:* Built act-it-out mode (`memecam/act.py`,
`python -m memecam.act [ids]`):
- The meme's picture shows in the corner, and SPACE starts a 3 s
  countdown, then 1 s of recording.
- The recording is averaged (`average_detections`; parts seen in fewer
  than half the frames are dropped, hands matched left to right) and saved
  by `library.save_acted` (source becomes acted).
- The overlay now draws acted memes fitted to your face's box (centre
  between forehead and chin, size, tilt).

The visual check found Imgflip's white caption bars (Pikachu 40%, Monkey
Puppet 35%), which were cropped off in `memes.json`. Also fixed: animation
durations now stay aligned when an odd-sized frame is skipped. 14 new tests
(108 total). Stage 1 is complete.

**43.**
> would you be able to rerecord

*Outcome:* Explained re-recording: `python -m memecam.act <id>` redoes any
meme, also photo memes. Setting `"source": "image"` and rebuilding goes back
to the photo reference.

**44.**
> commit and push step 5

*Outcome:* Committed step 5 (act-it-out) and pushed it to `origin/main`.

**45.**
> is this project scalable for adding your own custom pictures. i have this hamster tounge out meme that i want to add

*Outcome:* Explained the add-a-meme workflow (drop the file in, build, act
it out) and how it scales. Noted that MediaPipe's blendshapes have no
`tongueOut`, so the mouth shape is what gets matched.

**46.**
> what does --preview do

*Outcome:* Explained the annotated previews in `memes/preview/`.

**47.**
> where is the model located

*Outcome:* Explained that the MediaPipe models are in `models/` (gitignored,
downloaded by script) and that MemeCam has no trained model of its own
until stage 2.

**48.**
> already added the hamster meme, what next

*Outcome:* Confirmed 15 of 15 memes are ready: the user acted the hamster
and the 4 cartoons, and the uppercase `.JPG` is still gitignored. Flagged
that Mocking Spongebob was recorded with 2 hands, the name typo, and an
optional crop.

**49.**
> commit and push the recordings

*Outcome:* Committed the user's acted references and the hamster meme entry,
and pushed them.
