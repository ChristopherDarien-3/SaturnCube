# Detectors: YOLO and DINO

`sc.detectors` has two preset object detectors with the same `fit`, `predict` and `evaluate` calls, for any list of classes.

| Preset | What it is | Also needs |
|---|---|---|
| `sc.detectors.DINO` | a DINOv2 backbone with a small centre-point head | `saturncube[opencv]`; downloads DINOv2 the first time |
| `sc.detectors.YOLO` | YOLOv8n through Ultralytics | `saturncube[opencv]` and `pip install ultralytics` |

Ultralytics is licensed AGPL-3.0 and SaturnCube is MIT, so it is not installed for you. Check that its licence suits your
project.

## Train on YOLO-format data

```python no-run
import saturncube as sc

train = sc.detectors.read_yolo_folder("data/images/train", "data/labels/train")
test = sc.detectors.read_yolo_folder("data/images/val", "data/labels/val")

model = sc.detectors.DINO(["person", "hardhat", "vest"])  # frozen backbone; frozen=False fine-tunes it
model.fit(train, epochs=50, batch=8)
print(model.evaluate(test))
model.save("detector.pt")
model = sc.detectors.DINO.load("detector.pt")

yolo = sc.detectors.YOLO(["person", "hardhat", "vest"])   # starts from COCO weights
yolo.fit(train, epochs=50)
print(yolo.evaluate(test))
```

The class list must be in the order of the class numbers in your label files.

## Records and predictions

A record is `(image path, boxes, class numbers)`. Boxes are `x1, y1, x2, y2` from 0 to 1. `predict` returns one row per box:
those four numbers, the score and the class number.

```python
import saturncube as sc

truth = {"a.jpg": [[0.1, 0.1, 0.5, 0.9]]}
found = {"a.jpg": [[0.1, 0.1, 0.5, 0.9, 0.8]]}
print(sc.evaluate_detections(truth, found)["map"])  # 1.0
```

## Limits

- `evaluate` reports mAP at IoU 0.5, not COCO mAP.
- The DINO head is deliberately simple and has not been compared with mature detectors.
- The presets have been tested on tiny synthetic data, not benchmarked. [Tutorial 9](../tutorials/09-visionlab-ppe.md)
  keeps its own copy of the DINO head, so the experiment does not change when these presets do.
