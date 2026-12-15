# MemeCam

## Purpose and Goal

MemeCam is a real-time computer-vision application. It watches a webcam feed,
reads the user's facial expression, hand signs and body pose, and overlays the
most similar meme from a user-supplied library directly onto the user's face,
hand or body. The overlay moves, scales and tilts with the user.

The library is built from the memes themselves, with no gesture names and no
hand-written rules:

- **Photo memes:** MediaPipe is run on the meme image, and the detected face,
  hand or body landmarks become the meme's *reference pose*.
- **Cartoons, drawings and memes with no person in them:** the landmark models
  can't read these, so the user acts the meme out once on camera and their
  landmarks become the reference.

At runtime, the user's current landmarks are compared with every reference,
and the nearest one within a distance threshold is shown.

The project has two goals.

1. **Product goal:** a responsive, fun desktop app that turns any collection
   of meme images and GIFs into augmented-reality face, hand and body filters.
   Adding a meme takes only a file.
2. **Learning goal:** working through a full perception pipeline step by step:
   raw sensor frames, pretrained neural landmark models, feature engineering,
   similarity search, geometric image warping, and finally a supervised
   classifier trained on self-collected data. Each step is kept small enough to
   understand, test and explain.

| Stage | Matching method | Status |
|---|---|---|
| 1 | Nearest-neighbour search over normalized landmark features, one reference per meme | Done: viewer, meme library, matching, overlay, hold-to-show and act-it-out |
| 2 | Supervised classifier (scikit-learn or PyTorch) trained on several recorded examples per meme | Planned |

## Documentation

- [How it works, usage and features](usage.md): the per-frame pipeline, how to
  install and run it, controls, and implemented and planned features
- [Tech stack](tech-stack.md): languages, libraries, models and tooling, and why
  each was chosen
- [System architecture](architecture.md): modules, data flow, core data types
  and design decisions
- [Essential concepts](concepts.md): the computer-vision, machine-learning and
  software-engineering ideas the project relies on
- [AI prompt log](prompts.md): every prompt given to the AI assistant that
  built this project, in order

---

*These documents describe the code as it currently is. They are updated
whenever the code changes. The last update covers stage 1, step 5:
act-it-out mode, which completes stage 1.*
