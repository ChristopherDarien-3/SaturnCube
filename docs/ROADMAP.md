# Roadmap

The direction adopted on 2026-12-23: SaturnCube is, first, a framework for engineering and validating perception
architectures. The framework is the core; applications prove it. NLP, document intelligence and multimodal
systems stay on the long-term roadmap, not as competing priorities today.

## Now

- **Depth before breadth:** no new model types until the composition path is verified against references and measured.
  [VERIFICATION.md](VERIFICATION.md) records what is covered.
- **The VisionLab pilot** (`examples/visionlab_pilot.py`): finish it on the real dataset and compare it with the
  raw-PyTorch notebook on engineering time, infrastructure removed, bugs, ease of adding a new architecture and
  reproducibility. An abstraction that does not pay for itself is dropped.
- **Efficient training:** profile SaturnCube's own overhead, optimize the hot paths, and integrate compilation,
  export and quantization only where they show a measured benefit. No rewrite.

## Next

- **Perception engineering:** detection data and metrics, transform pipelines, more vision blocks.
- **Research protocols:** experiment declarations, manifests and fair comparisons as the default workflow.
- **Validation:** Sentinel and the research checks feeding the same record.

## Later

- **NLP / document intelligence** and **multimodal systems** as second applications, once the first ships.
- Deferred but useful: more biologically inspired models (STDP, liquid networks, neural cellular automata, ART,
  Hodgkin-Huxley neurons), more search and planning (CMA-ES, NEAT, MAP-Elites, Bayesian optimization, A*, Monte
  Carlo tree search, SAT/SMT synthesis), program repair and mutation testing, text input inside `sc.benchmark`,
  subword tokenisation for `TextModel`, graph data preparation, larger image architectures and GPU benchmarking.

## Already in the tree

The 0.8.x line shipped the architecture builder, fair benchmarking with calibration, language-model training,
the optional Hugging Face / PEFT / MLflow / OpenCV integrations, Sentinel, the generated code maps and the
research primitives (`Trainer`, `ModuleGraph`, `Experiment`, detection helpers). The
[changelog](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/CHANGELOG.md) has the details.
