"""VisionLab: YOLOv8n against DINOv2-Small for PPE detection with few labels.

The plan, with what would count as a negative result, is docs/tutorials/09-visionlab-ppe.md.

    pip install "saturncube[opencv]" ultralytics
    python examples/visionlab_ppe.py --smoke        # a few minutes on CPU: checks the plumbing, the numbers mean nothing
    python examples/visionlab_ppe.py                # the experiment (use a GPU, for example Colab)

Data: the free 200-image synthetic sample by Simuletic (CC BY-NC 4.0, non-commercial use only). It is downloaded, never
committed. The published validation folder (38 images) is used as the test set and is never used for any choice;
every model trains for a fixed number of epochs and its last weights are scored.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import saturncube as sc
from saturncube.detection import evaluate_detections, find_images, letterbox, letterbox_boxes, nms, read_yolo_labels

DATA_URL = "https://github.com/Simuletic/cctv-ppe-compliance-detection-dataset"
DATA_COMMIT = "904be1bc055671e1b225bc2202835cbf65331b85"
NAMES = ["person", "hardhat", "hardhat_wrong", "no_hardhat", "vest", "vest_wrong", "no_vest", "gloves", "no_gloves"]
MODELS = ["yolo-coco", "yolo-scratch", "dino-frozen", "dino-finetune"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- data ---
def get_data(folder):
    if not os.path.isdir(folder):
        subprocess.run(["git", "clone", "-q", DATA_URL, folder], check=True)
        subprocess.run(["git", "-C", folder, "checkout", "-q", DATA_COMMIT], check=True)
    return read_split(folder, "train"), read_split(folder, "val")


def read_split(folder, split):
    """[(path, boxes (N, 4) normalized xyxy, classes (N,))]. The YOLO files are read directly, so class ids are kept."""
    records = []
    for path in find_images(os.path.join(folder, "images", split)):
        height, width = sc.vision_io.load_image(path).shape[:2]
        label = os.path.join(folder, "labels", split, os.path.splitext(os.path.basename(path))[0] + ".txt")
        boxes, classes = read_yolo_labels(label, width, height)
        records.append((os.path.abspath(path), boxes / [width, height, width, height], classes))
    if not records:
        raise ValueError("no images in %s/images/%s" % (folder, split))
    return records


def subset(records, fraction, seed):
    """A seeded sample. For one seed, a smaller fraction is contained in every larger one."""
    order = np.random.default_rng(seed).permutation(len(records))
    return [records[i] for i in order[:max(1, math.ceil(fraction * len(records)))]]


# ---------------------------------------------------------------- the scorer both model families share ---
def score(records, predictions, conf=0.25):
    """mAP@0.5 per class (mean over classes present), and precision and recall of boxes with score >= conf.
    predictions: {path: (M, 6) rows x1, y1, x2, y2 (normalized), score, class}."""
    ap, true_positive, predicted, total = {}, 0.0, 0, 0
    for c, name in enumerate(NAMES):
        truth = {path: boxes[classes == c] for path, boxes, classes in records}
        n = sum(len(v) for v in truth.values())
        if not n:
            continue
        mine = {path: p[p[:, 5] == c][:, :5] for path, p in predictions.items()}
        ap[name] = evaluate_detections(truth, mine)["map"]
        confident = {path: p[p[:, 4] >= conf] for path, p in mine.items()}
        count = sum(len(p) for p in confident.values())
        if count:
            true_positive += evaluate_detections(truth, confident)["recall"] * n
        predicted, total = predicted + count, total + n
    return {"map50": float(np.mean(list(ap.values()))), "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / total, "ap50": ap}


# ---------------------------------------------------------------- DINOv2 with a small detection head ---
class StandInBackbone(nn.Module):
    """--smoke only: random patch features of DINOv2-Small's shape, so no download is needed."""

    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3, 384, 14, stride=14)

    def forward_features(self, x):
        return {"x_norm_patchtokens": self.patches(x).flatten(2).transpose(1, 2)}


class Detector(nn.Module):
    """Patch features, upsampled twice, then per class: a centre heatmap and (dx, dy, log w, log h) for each cell.
    Boxes are per class because a person and their vest can share a centre."""

    def __init__(self, backbone, frozen):
        super().__init__()
        self.backbone, self.frozen = backbone, frozen
        self.backbone.requires_grad_(not frozen)
        self.neck = nn.Sequential(nn.ConvTranspose2d(384, 128, 2, 2), nn.GroupNorm(8, 128), nn.GELU(),
                                  nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU())
        self.heat = nn.Conv2d(128, len(NAMES), 1)
        self.box = nn.Conv2d(128, 4 * len(NAMES), 1)
        nn.init.constant_(self.heat.bias, -4.6)  # start at about 1% object probability

    def forward(self, x):
        grid = x.shape[-1] // 14
        if self.frozen:
            self.backbone.eval()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        features = self.neck(tokens.transpose(1, 2).reshape(len(x), 384, grid, grid))
        side = features.shape[-1]
        return self.heat(features), self.box(features).view(len(x), len(NAMES), 4, side, side)


def targets(boxes, classes, side):
    """Heatmap (C, side, side), box values (C, 4, side, side) and the mask (C, side, side) of object centres."""
    heat = torch.zeros(len(NAMES), side, side)
    value, mask = torch.zeros(len(NAMES), 4, side, side), torch.zeros(len(NAMES), side, side)
    ys, xs = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    for (x1, y1, x2, y2), c in zip((np.clip(boxes, 0, 1) * side).tolist(), classes.tolist()):
        w, h = max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        i, j = min(int(cy), side - 1), min(int(cx), side - 1)
        sigma = max(min(w, h) / 6, 0.7)
        heat[c] = torch.maximum(heat[c], torch.exp(-((ys - i) ** 2 + (xs - j) ** 2) / (2 * sigma ** 2)))
        value[c, :, i, j] = torch.tensor([cx - j, cy - i, math.log(w), math.log(h)])
        mask[c, i, j] = 1
    return heat, value, mask


def detection_loss(output, heat, value, mask):
    """CenterNet's focal loss on the heatmap plus L1 on the box values at object centres."""
    logits, boxes = output
    p, positive = logits.sigmoid(), mask
    focal = -(F.logsigmoid(logits) * (1 - p) ** 2 * positive
              + F.logsigmoid(-logits) * p ** 2 * (1 - heat) ** 4 * (1 - positive)).sum()
    l1 = ((boxes - value).abs() * mask.unsqueeze(2)).sum()
    return (focal + l1) / mask.sum().clamp(min=1)


def decode(logits, boxes, floor=0.001, top=100):
    """One image's output -> (M, 6) rows x1, y1, x2, y2 (normalized), score, class, after per-class NMS."""
    side = logits.shape[-1]
    p = logits.sigmoid()
    peaks = p * (F.max_pool2d(p[None], 3, 1, 1)[0] == p)
    scores, index = peaks.flatten().topk(min(top, peaks.numel()))
    keep = scores >= floor
    scores, index = scores[keep], index[keep]
    c, rest = index // (side * side), index % (side * side)
    i, j = rest // side, rest % side
    dx, dy, lw, lh = boxes[c, :, i, j].unbind(1)
    cx, cy, w, h = j + dx, i + dy, lw.clamp(max=8).exp(), lh.clamp(max=8).exp()
    rows = torch.stack([(cx - w / 2) / side, (cy - h / 2) / side, (cx + w / 2) / side, (cy + h / 2) / side,
                        scores, c.float()], 1).cpu().numpy()
    kept = [rows[rows[:, 5] == k][nms(rows[rows[:, 5] == k, :4], rows[rows[:, 5] == k, 4])] for k in np.unique(rows[:, 5])]
    return np.concatenate(kept) if kept else np.zeros((0, 6))


def prepare(image, size):
    """RGB uint8 image -> (normalized CHW float32, ratio, pad), letterboxed."""
    boxed, ratio, pad = letterbox(image, size)
    return ((boxed.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1), ratio, pad


class DinoModel:
    def __init__(self, name, args):
        backbone = (StandInBackbone() if args.smoke else
                    torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True))
        self.net = Detector(backbone, frozen=name == "dino-frozen").to(args.device)
        self.args = args

    def fit(self, records, seed, run_dir):
        args, size = self.args, self.args.imgsz
        side = 2 * (size // 14)
        images = {path: sc.vision_io.load_image(path) for path, _, _ in records}
        rng = np.random.default_rng(seed)

        def batches():  # a new iterator each epoch: sc.Trainer calls this
            order = rng.permutation(len(records))
            for start in range(0, len(order), args.batch):
                rows = []
                for index in order[start:start + args.batch]:
                    path, boxes, classes = records[index]
                    image = images[path]
                    height, width = image.shape[:2]
                    if rng.random() < 0.5:  # the only augmentation: a mirror image
                        image = image[:, ::-1].copy()
                        boxes = np.stack([1 - boxes[:, 2], boxes[:, 1], 1 - boxes[:, 0], boxes[:, 3]], 1)
                    x, ratio, pad = prepare(image, size)
                    placed = letterbox_boxes(boxes * [width, height, width, height], ratio, pad) / size
                    rows.append((torch.from_numpy(x),) + targets(placed, classes, side))
                yield tuple(torch.stack(column).to(args.device) for column in zip(*rows))

        head = [p for n, p in self.net.named_parameters() if not n.startswith("backbone")]
        groups = [{"params": head, "lr": 1e-3}]
        if not self.net.frozen:
            groups.append({"params": list(self.net.backbone.parameters()), "lr": 1e-5})
        trainer = sc.Trainer(self.net, torch.optim.AdamW(groups, weight_decay=0.05), device=args.device)
        trainer.fit(batches, lambda b: {"loss": detection_loss(self.net(b[0]), b[1], b[2], b[3])}, epochs=args.epochs)

    def predict(self, image):
        self.net.eval()
        x, ratio, pad = prepare(image, self.args.imgsz)
        with torch.no_grad():
            logits, boxes = self.net(torch.from_numpy(x)[None].to(self.args.device))
        rows = decode(logits[0], boxes[0])
        height, width = image.shape[:2]
        xy = (rows[:, :4] * self.args.imgsz - np.tile(pad, 2)) / ratio
        rows[:, :4] = np.clip(xy / [width, height, width, height], 0, 1)
        return rows

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())


# ---------------------------------------------------------------- YOLOv8n ---
class YoloModel:
    def __init__(self, name, args):
        from ultralytics import YOLO
        self.YOLO, self.args = YOLO, args
        self.model = YOLO("yolov8n.pt" if name == "yolo-coco" and not args.smoke else "yolov8n.yaml")

    def fit(self, records, seed, run_dir):
        args = self.args
        os.makedirs(run_dir, exist_ok=True)
        listing = os.path.join(run_dir, "train.txt")
        with open(listing, "w", encoding="utf-8") as f:
            f.write("\n".join(path for path, _, _ in records))
        config = os.path.join(run_dir, "data.yaml")
        with open(config, "w", encoding="utf-8") as f:  # "val" is required; it is the training list, never the test set
            json.dump({"train": os.path.abspath(listing), "val": os.path.abspath(listing), "names": NAMES}, f)
        plain = dict(mosaic=0.0, scale=0.0, translate=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0) \
            if args.yolo_plain_aug else {}
        self.model.train(data=config, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=seed, val=False,
                         device=args.device, project=os.path.abspath(run_dir), name="train", exist_ok=True, plots=False,
                         workers=0, verbose=False, **plain)
        self.model = self.YOLO(str(self.model.trainer.last))

    def predict(self, image):
        out = self.model.predict(image[:, :, ::-1], conf=0.001, iou=0.5, max_det=100, imgsz=self.args.imgsz,
                                 device=self.args.device, verbose=False)[0].boxes  # Ultralytics takes BGR arrays
        return np.concatenate([out.xyxyn.cpu().numpy(), out.conf.cpu().numpy()[:, None],
                               out.cls.cpu().numpy()[:, None]], 1)

    def n_params(self):
        return sum(p.numel() for p in self.model.model.parameters())


def save_image(path, boxes, classes, prediction, folder, conf=0.25):
    """Write one test image twice, side by side: the labels (left) and the predictions scoring >= conf (right).
    Diagnostic only: it reads the predictions and changes nothing."""
    import cv2
    image = sc.vision_io.load_image(path)
    height, width = image.shape[:2]
    confident = prediction[prediction[:, 4] >= conf]
    panels, font = [], max(0.4, width / 2000)  # text grows with the image
    for title, rows, color in (
            ("labels", [(b, NAMES[c]) for b, c in zip(boxes, classes)], (0, 220, 0)),
            ("predictions", [(r[:4], "%s %.2f" % (NAMES[int(r[5])], r[4])) for r in confident], (255, 60, 60))):
        panel = np.ascontiguousarray(image).copy()
        for box, text in rows:
            x1, y1, x2, y2 = (np.asarray(box) * [width, height, width, height]).round().astype(int).tolist()
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
            cv2.putText(panel, text, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, font, color, 2 if font > 0.6 else 1, cv2.LINE_AA)
        cv2.putText(panel, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        panels.append(panel)
    os.makedirs(folder, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0] + ".jpg"
    ok, data = cv2.imencode(".jpg", np.hstack(panels)[:, :, ::-1])  # OpenCV writes BGR
    if not ok:
        raise RuntimeError("could not encode " + name)
    data.tofile(os.path.join(folder, name))  # unlike cv2.imwrite, also works with non-ASCII paths on Windows


# ---------------------------------------------------------------- the experiment ---
def run(name, fraction, seed, train, test, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = (YoloModel if name.startswith("yolo") else DinoModel)(name, args)
    chosen = subset(train, fraction, seed)
    start = time.perf_counter()
    run_dir = os.path.join(args.out, "%s_%g_%d" % (name, fraction, seed))
    model.fit(chosen, seed, run_dir)
    seconds = time.perf_counter() - start
    cuda = str(args.device).startswith("cuda")
    predictions = {path: model.predict(sc.vision_io.load_image(path)) for path, _, _ in test}
    if args.save_images:  # now, while the trained model is loaded; outside every timed section
        for path, boxes, classes in test:
            save_image(path, boxes, classes, predictions[path], os.path.join(run_dir, "images"))
    image = sc.vision_io.load_image(test[0][0])
    model.predict(image)  # warm up
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(20):
        start = time.perf_counter()
        model.predict(image)
        times.append(time.perf_counter() - start)
    return {"model": name, "fraction": fraction, "seed": seed, "train_images": len(chosen), "train_s": round(seconds, 1),
            "latency_ms": round(1000 * float(np.median(times)), 1), "params": model.n_params(),
            "inference_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
            **score(test, predictions)}


def summary(runs):
    lines = ["model          labels  images  mAP@0.5 (mean, min-max)  precision  recall  ms/image      params"]
    for name in MODELS:
        for fraction in sorted({r["fraction"] for r in runs}, reverse=True):
            rows = [r for r in runs if r["model"] == name and r["fraction"] == fraction]
            if not rows:
                continue
            maps = [r["map50"] for r in rows]
            lines.append("%-14s %5.0f%% %7d   %.3f (%.3f-%.3f)        %.3f    %.3f  %8.1f  %10s" % (
                name, 100 * fraction, rows[0]["train_images"], np.mean(maps), min(maps), max(maps),
                np.mean([r["precision"] for r in rows]), np.mean([r["recall"] for r in rows]),
                np.mean([r["latency_ms"] for r in rows]), "{:,}".format(rows[0]["params"])))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/ppe", help="dataset folder; cloned there if it does not exist")
    p.add_argument("--out", default="results/visionlab_ppe")
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.5, 0.25, 0.1])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=448, help="must be a multiple of 224 (both 14 and 32 divide it)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--yolo-plain-aug", action="store_true", help="turn off YOLO's mosaic, scale and colour augmentation")
    p.add_argument("--save-images", action="store_true",
                   help="for every run, save the test images with labelled and predicted boxes")
    p.add_argument("--smoke", action="store_true", help="tiny run with random stand-in weights")
    args = p.parse_args(argv)
    if args.imgsz % 224:
        p.error("--imgsz must be a multiple of 224")
    train, test = get_data(args.data)
    if args.smoke:
        args.epochs, args.seeds, args.fractions, args.imgsz, args.batch = 1, 1, [0.1], 224, 4
        args.out, train, test = args.out + "_smoke", train[:40], test[:4]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "results.json")
    config = {"imgsz": args.imgsz, "epochs": args.epochs, "batch": args.batch, "yolo_plain_aug": args.yolo_plain_aug,
              "smoke": args.smoke, "data_commit": DATA_COMMIT, "saturncube": sc.__version__, "torch": torch.__version__,
              "device": torch.cuda.get_device_name() if str(args.device).startswith("cuda") else str(args.device),
              "split": sc.split_hash([os.path.basename(r[0]) for r in train], [os.path.basename(r[0]) for r in test])}
    runs = []
    if os.path.exists(path):  # resume after a disconnect, but never mix settings
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved["config"] != config:
            raise SystemExit("%s was made with other settings; use another --out" % path)
        runs = saved["runs"]
    done = {(r["model"], r["fraction"], r["seed"]) for r in runs}
    for seed in range(args.seeds):
        for fraction in args.fractions:
            for name in args.models:
                if (name, fraction, seed) in done:
                    continue
                print("== %s, %g of the labels, seed %d" % (name, fraction, seed), flush=True)
                runs.append(run(name, fraction, seed, train, test, args))
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"config": config, "runs": runs}, f, indent=2)
    print(summary(runs))
    print("saved", path)
    return runs


if __name__ == "__main__":
    main()
