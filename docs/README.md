# MemeCam

## Purpose and Goal

MemeCam is a real-time computer-vision application. It watches a webcam feed,
recognizes facial expressions, hand signs and body poses, and shows a meme that
matches the gesture. For example, an open mouth shows a "shocked" meme.

The project has two goals.

1. **Product goal:** a responsive, fun desktop app that maps human gestures to
   images, with a gesture-to-meme mapping that users can edit.
2. **Learning goal:** working through a full perception pipeline step by step,
   from raw sensor frames to pretrained neural landmark models, then
   hand-written decision rules, and finally a supervised classifier trained on
   self-collected data. Each stage is kept small enough to understand, test and
   explain.

The project is built in two stages. Both feed into the same downstream code.

| Stage | Gesture recognition method | Status |
|---|---|---|
| 1 | Hand-written rules over landmarks and blendshapes | In progress: viewer done, rules next |
| 2 | Supervised classifier (scikit-learn or PyTorch) trained on recorded examples | Planned |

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
whenever the code changes. The last update covers stage 1, step 1: the
landmark viewer.*
