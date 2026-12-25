# Plan

## Goal

SaturnCube is an experimental architecture research system, not another general ML framework: an open-source
framework for engineering and validating neural architectures through one interface, with perception as its
first application focus. Its user is the researcher who has a novel architecture and needs an experiment to be
running, validated and reproducible without rebuilding the plumbing every time.

The strategy adopted on 2026-12-23:

1. **The framework is the core.** Architecture composition, research protocols, validation, reproducibility
   and efficient training.
2. **VisionLab is the first flagship application.** Finish it, measure the results, and show that SaturnCube
   genuinely improves research engineering.
3. **Perception is the initial market identity.** NLP, document intelligence and multimodal systems stay on
   the long-term roadmap, not as competing priorities today.

Not a replacement for PyTorch, Keras, Lightning, Hugging Face or MLflow. No performance rewrite either:
SaturnCube profiles its own overhead, optimizes the hot paths, and integrates compilation, export and
quantization only where they show a measured benefit.

## Evidence: the VisionLab audit

The notebook (`VisionLab_Research.ipynb`, 36 cells, about 1,100 lines of code) compares JEPA and YOLO on drone
detection. Where each part came from:

| Notebook need | SaturnCube offered | Had to be written by hand | The gap it names |
|---|---|---|---|
| Dataset discovery, YOLO / VOC / COCO parsing, image-level splits (about 200 lines) | `load_dataset` / `Dataset` for tables and text; `ImageFolder` for images | parsing, a `Record` type, a positive-preserving split | detection data: boxes and their formats |
| Letterbox, degradations, tensor conversion (about 100 lines) | `vision_io` load / resize | the transform pipeline | a transform pipeline (Albumentations is the ecosystem) |
| Detection metrics: class-agnostic mAP, IoU (about 96 lines) | classification / regression / calibration metrics in `benchmark` | box ops and average precision | box primitives and detection metrics |
| YOLO adapter, training, reduced labels (about 105 lines) | nothing | Ultralytics wrapper | a baseline adapter is optional; Ultralytics owns it |
| Representation probe (about 106 lines) | `sc.create` for the SSL models, `sc.MLP`, `sc.benchmark` with groups | only glue | **this is the one place SaturnCube did the work** |
| JEPA encoder | `sc.CNNNet(...).features` | a wrapper around an internal submodule | named, guaranteed interfaces instead of reaching in |
| JEPA training: mask, target, EMA, predictor, param groups, scheduler, clipping (about 270 lines) | `BaseModel.fit` with a fixed loss; no EMA; no param groups | the whole loop | **a composable training loop** |
| Detector head, targets, loss, decode, NMS | nothing | the research math | leave it to the researcher |
| Reproducibility manifest (about 19 lines) | nothing | hashes, versions, config dump | an experiment manifest |

What the audit says:

1. SaturnCube's real contribution in this notebook is the representation benchmark and the CNN trunk. That is
   the component-library identity working, but only for one third of the pipeline.
2. Most of the hand-written lines are the research itself (masking, loss, targets, decode). SaturnCube must not
   take those away. The repeated engineering is the loop, the data plumbing, the metrics and the record.
3. The single largest SaturnCube-adjacent chunk is the training loop. That is where the first abstraction should
   be spent.

## Design principles

1. **Own the repeated research engineering, not the research.** The mask, the loss and the target update stay
   the researcher's code. The loop around them, the data plumbing, the metrics and the record are ours.
2. **Integrate the ecosystem, do not replace it** (the project's existing rule). PyTorch owns tensors and autograd,
   Hugging Face owns pretrained models, MLflow owns tracking, Optuna owns HPO, torchvision owns dataset formats,
   Ultralytics owns YOLO.
3. **Every abstraction is paid for by a real consumer.** The first consumer is the VisionLab pilot. An API the
   pilot does not use does not ship, and a pilot rewrite that is *more* complicated than the notebook means the
   abstraction is wrong.
4. **Shorter code is not the claim.** The claim is fewer engineering hours and fewer errors per experiment. It
   must be measured (implementation time, error and correction cycles, debugging time, reproducibility,
   correctness), never inferred from line count.

## Proposed core abstractions (v1)

Ordered by what the pilot needs first. Names are proposals.

| Abstraction | Owns | Does not own | Built on |
|---|---|---|---|
| `sc.Trainer` (the loop) | a step protocol (`step(batch) -> dict` with at least `loss`), hooks (step / epoch / end), gradient accumulation and clipping, optimizer and scheduler, EMA of a named module, history and a `TrainingReport` | the loss, the targets, the model | `base.py`'s conventions, not `BaseModel.fit` |
| `sc.ModuleGraph` (composition) | named slots (`encoder`, `predictor`, `target`, `head`), shape probing on a sample input, per-slot parameter groups, freezing a slot | how the slots connect mathematically | the measured validation of `architecture.py` |
| `sc.Experiment` (protocol) | a declaration of dataset, seeds, factors (ablations), metrics and the run function; the design matrix (`experiment.py` already has factorial / hypercube designs); paired statistics (`benchmark`); a manifest (versions, config and split hashes, platform, git commit) | tracking UI, HPO, dataset download | `evaluation.benchmark`, `experiment.py`, `MLflowCallback` |
| Detection data helpers | box formats and a loader for YOLO / VOC / COCO, letterbox, splits | augmentation zoo (Albumentations) | `data.py`, `vision_io` |
| Box and detection metrics | `box_iou`, `nms`, average precision, mAP | a detector zoo | `evaluation.py` |

`sc.Trainer` is the Lightning idea reduced to a step protocol and hooks. That reduction is deliberate: the
differentiator is not the loop itself but that it plugs into SaturnCube's report, protocol, statistics and
manifest, and stays usable with a bare `nn.Module`. `BaseModel.fit` stays as the "pick a model and train it"
path; the Trainer is the escape hatch for research loops.

`sc.ModuleGraph` is not `Architecture(encoder=..., heads={...})` as a dictionary. The dictionary is easy; the
value is the measured interface check (what shape each slot takes and gives), parameter grouping (so the Trainer
can use different learning rates and freeze the target) and a summary a reader can trust. `Architecture` today
stacks sequence blocks; the graph is the general form for non-sequential research models.

## What SaturnCube should not become

Another general ML framework, another model zoo, another experiment tracker, a wrapper around every PyTorch
operation, or an AI that invents architectures. Nor a defense software platform: the applications are
perception, information analysis, simulation and human-supervised decision support, not weaponization. The
review's table is right, and the existing LESSONS rule ("rebuild nothing the ecosystem has") is the same rule.

## The pilot and its success metric

Rewrite the VisionLab notebook on the new abstractions with the research math unchanged. The pilot must prove
not only that SaturnCube works but that it **reduces implementation effort or improves experimental rigor
compared with raw PyTorch**: the same experiment in the notebook and in the pilot, compared on engineering time,
infrastructure lines removed, bugs and manual corrections, ease of adding a new architecture, and
reproducibility. Success is measured as the non-research code removed (loop, data plumbing, metrics, manifest)
and the errors it carried, not as the share of the notebook that imports SaturnCube. If the SaturnCube version is
harder to follow or no faster to build than the original, the design is rejected.

**Measuring the 60-70% goal.** The notebook is 950 non-blank, non-comment code lines in 19 code cells (counted
2026-12-23). Per cell, each line is classified as one of: covered (the work goes through a SaturnCube API, old or
new), research (the algorithm itself: mask, loss, targets, decode, a baseline's own training), or plumbing that
SaturnCube does not cover yet. The goal counts covered lines, not imported cells, and only a run of the rewritten
notebook can confirm the classification. The SaturnCube-managed share is reported both by lines and by cells,
because a cell that uses SaturnCube for its infrastructure still contains research math.

## Roadmap

1. **The VisionLab pilot:** finish it on the real dataset and compare it with the raw-PyTorch notebook on the
   criteria above. Keep or reject each abstraction from that evidence.
2. **Perception engineering:** detection data and metrics, transform pipelines, and efficient training
   (profiled overhead, AMP, compilation / export / quantization where measured).
3. **The framework core:** `Trainer` and `ModuleGraph` as the pilot proves them, then the `Experiment` protocol
   and manifest.
4. **A second application:** document intelligence / NLP, only after the first pilot ships.
5. **External validation:** researchers outside the project, measuring implementation time and adoption.

## Open questions

- Does `Trainer` live beside `BaseModel.fit` or should `fit` be expressed through it? Two paths risk two
  conventions (`history_`, reports); one implementation behind both avoids that.
- Detection data: own the YOLO / VOC / COCO loaders or integrate torchvision's datasets? Recommendation:
  integrate for formats, own box ops and metrics (small, stable math).
- Does `sc.Experiment` earn its place over MLflow plus `sc.benchmark`? It must if it stays a declaration and a
  manifest, and delegates tracking.
- Is `ModuleGraph` a new type or an extension of `Architecture`? A new type first; merging later if the pilot
  proves one shape.
- Which single experiment demonstrates the framework's reason to exist? The pilot's JEPA-vs-YOLO comparison is
  the candidate.

## Next steps

- [x] Settle the `Trainer` step protocol with the JEPA loop as the first consumer
- [x] Prototype `ModuleGraph` on the JEPA detector (encoder / target / predictor / head)
- [x] Decide the detection data and metric ownership from the pilot's needs
- [ ] Rewrite VisionLab, then measure (the rewrite runs; the real-dataset run and its measurement need the user)

## Done

## Notes
