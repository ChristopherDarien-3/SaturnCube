# Tutorial 9: VisionLab, YOLOv8n against DINOv2-Small with few labels

The script is [`examples/visionlab_ppe.py`](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/examples/visionlab_ppe.py).
The experiment has not been run yet, so this page holds the plan and no results.

## Question

When labelled data is scarce, does a self-supervised backbone (DINOv2-Small) with a small detection head find PPE better
than YOLOv8n?

## Models

| Name | Starts from | Trains |
|---|---|---|
| `yolo-coco` | COCO detection weights | everything |
| `yolo-scratch` | random weights | everything |
| `dino-frozen` | DINOv2 weights | the head |
| `dino-finetune` | DINOv2 weights | the head and, at a lower rate, the backbone |

`yolo-coco` against the DINO models compares two whole pretrained pipelines. COCO pretraining used box labels and DINOv2's
did not use any, and the two used different images. `yolo-scratch` shows how much pretraining gives YOLO. No row isolates
the architecture.

## Data

The free sample of Simuletic's CCTV PPE Compliance Detection Dataset: 200 synthetic images, 9 classes, CC BY-NC 4.0
(non-commercial). 162 training images and 38 test images. Label fractions of 100%, 50%, 25% and 10% are 162, 81, 41 and
17 images, and each smaller set is inside the larger ones. 1% would be 2 images, so it is left out.

The test set is small: `vest_wrong` has 4 boxes there, `no_vest` 5 and `hardhat_wrong` 8, so their per-class scores are
very noisy. The images are synthetic, so the results say nothing about real cameras.

## Measures

mAP at IoU 0.5 averaged over classes, precision and recall at confidence 0.25, time per image, parameters, and peak GPU
memory at inference. One scorer, built on `saturncube.detection.evaluate_detections`, is used for every model. It is not
COCO mAP and will not match Ultralytics' printed numbers.

The scorer handles one class at a time, so the script calls it once per class. With one object found and one missed:

```python
from saturncube.detection import evaluate_detections

truth = {"site.jpg": [[10, 10, 50, 90], [60, 10, 90, 90]]}
found = {"site.jpg": [[10, 10, 50, 90, 0.9]]}  # x1, y1, x2, y2, score
result = evaluate_detections(truth, found)
print(result["precision"], result["recall"], result["map"])  # 1.0 0.5 0.5
```

A model that finds nothing scores zero:

```python
print(evaluate_detections(truth, {}))  # {'map': 0.0, 'precision': 0.0, 'recall': 0.0}
```

## Decided before running

- Three seeds. Every model trains for 50 epochs and its last weights are scored; nothing is tuned on the test images.
- "DINOv2 helps when labels are scarce" needs `dino-frozen` or `dino-finetune` to beat `yolo-coco` at 10% labels in the
  mean, with the lowest DINO seed above the highest YOLO seed. Anything less is reported as no clear difference.
- A DINO loss is a result too. The head here is simple, while YOLOv8n's detector and augmentation are mature, so it would
  not show that DINOv2 features are poor.
- YOLO keeps its default augmentation and DINO only mirrors images. Repeat YOLO with `--yolo-plain-aug` to see how much
  of a gap is augmentation.

## What this says about SaturnCube

SaturnCube supplies the box reading, letterboxing, NMS, average precision and the training loop (`sc.Trainer`). It does not
use `sc.Architecture`, so this experiment does not test architecture composition.

## Run it

In Colab, choose a GPU runtime, then:

```bash no-run
git clone https://github.com/ChristopherDarien-3/SaturnCube
cd SaturnCube
pip install -e ".[opencv]" ultralytics
python examples/visionlab_ppe.py --smoke
python examples/visionlab_ppe.py --save-images
```

Add `--save-images` to the full run to get, for each training, every test image with its labels and its predictions
(confidence 0.25 and above) side by side. It does not change the training or the scores. Trained DINO models are not saved,
so a run that is already in `results.json` gets no images later. The pictures are derived from the non-commercial data.

The full run is 48 trainings. Results are saved after each one, so running the same command again continues where it
stopped, as long as the `results` folder survives (save it to Google Drive if the runtime may disconnect). Ultralytics is
licensed AGPL-3.0; it is not a dependency of SaturnCube.
