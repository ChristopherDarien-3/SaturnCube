# Research workflows

The pieces SaturnCube adds for architecture research: a training loop you compose, a graph of named modules, detection helpers, and a declared experiment that records itself. They are all optional in the sense that the classic `fit` / `predict` / `evaluate` path does not need them.

## A training loop you compose

`sc.Trainer` runs the loop around a step you write, so a custom loss, an EMA target or two learning rates do not mean re-implementing the loop:

```python
import torch
import torch.nn as nn

import saturncube as sc

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
trainer = sc.Trainer(model, optimizer="adamw", lr=1e-2, clip_grad_norm=1.0)


def step(batch):
    x, y = batch
    pred = model(x).squeeze(1)
    return {"loss": nn.functional.mse_loss(pred, y), "mae": (pred - y).abs().mean()}


X, y = torch.randn(64, 4), torch.randn(64)
batches = [(X[i:i + 16], y[i:i + 16]) for i in range(0, 64, 16)]
trainer.fit(batches, step, epochs=2, val_batches=batches)
print(sorted(trainer.history_))
print(trainer.training_report()["status"])
```

```text output
['loss', 'mae', 'val_loss', 'val_mae']
ok
```

The step returns a dict whose `loss` is backpropagated; every other number is averaged into `history_`. Accumulation, clipping, the optimizer, the scheduler, EMA updates, validation and divergence errors are the Trainer's.

The loop is cheap on purpose: on a tiny classifier it is about 6% slower than the same hand-written loop, clipping adds the gradient-norm pass it needs, and validation adds a full extra pass over the data (`python scripts/profile_overhead.py` reproduces it). Gradient norms are only recorded when clipping is on, unless `track_gradients=True`.

## Named slots with a measured interface

`sc.ModuleGraph` keeps modules under names (`encoder`, `target`, `predictor`, `head`) as real submodules, checks the shapes between them, and gives per-slot parameter groups:

```python
graph = sc.ModuleGraph(encoder=nn.Linear(4, 8), head=nn.Linear(8, 2))
graph.connect("encoder", "head")
graph.validate({"encoder": torch.zeros(2, 4), "head": torch.zeros(2, 8)})
print(graph.shapes_["encoder"])
graph.freeze("head")
print(len(graph.groups()), len(graph.trainable_parameters()))
print(graph.summary())
```

```text output
{'input': (2, 4), 'output': (2, 8), 'params': 40}
1 2
slot     type    params  trainable  input -> output
-------  ------  ------  ---------  ----------------
encoder  Linear  40      40         (2, 4) -> (2, 8)
head     Linear  18      0          (2, 8) -> (2, 2)
```

## Detection data and metrics

The helpers a detector experiment needs: annotation readers for YOLO, VOC and COCO, letterboxing, image-level splits, box IoU, NMS and mean average precision:

```python
import numpy as np

print(sc.box_iou([[0, 0, 10, 10]], [[5, 5, 15, 15]]).round(4))
print(sc.nms([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], [0.9, 0.8, 0.7]).tolist())
gt = {"img1": [[0, 0, 10, 10], [20, 20, 30, 30]]}
pred = {"img1": [[0, 0, 10, 10, 0.9], [20, 20, 30, 30, 0.8], [80, 80, 90, 90, 0.5]]}
print(sc.evaluate_detections(gt, pred))
```

```text output
[[0.1429]]
[0, 2]
{'map': 1.0, 'precision': 0.6666666666666666, 'recall': 1.0}
```

`sc.discover_detection_dataset(root)` walks a folder of images with their label files (it reads images through `sc.vision_io`, so it needs the `opencv` extra), and `sc.split_records` splits them without letting all the positives land in one part.

## A declared experiment that records itself

`sc.Experiment` runs a design matrix (every factor combination, every seed), summarizes it, and carries a manifest of versions, config and split hashes:

```python
def run(lr, seed):
    return {"score": 1.0 - abs(lr - 0.1) + 0.01 * seed}

exp = sc.Experiment("lr-sweep", run=run, factors={"lr": [0.01, 0.1]}, seeds=[0, 1], metrics=["score"])
result = exp.run()
print(result.table())
print(result.manifest["config_hash"], result.manifest["metrics"])
```

```text output
Experiment 'lr-sweep': 4 runs
lr=0.01                          score 0.915 ± 0.005 (n=2)
lr=0.1                           score 1.005 ± 0.005 (n=2)
5228ef01185a ['score']
```

Write `result.to_dict()` as JSON next to the results: it holds every row and the manifest, so a run can be explained later.

## Fine-tuning a pretrained model

For work on top of Hugging Face models, the integrations cover Transformers (`sc.hf`), LoRA through PEFT (`HFModel.apply_lora`) and MLflow tracking; see [Hugging Face Transformers](../integrations/huggingface.md) and [PEFT / LoRA](../integrations/peft.md).
