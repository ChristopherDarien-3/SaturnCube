"""VisionLab pilot: the drone-detection JEPA experiment written with SaturnCube.

The counterpart of VisionLab_Research.ipynb. SaturnCube owns the infrastructure the notebook rebuilt by
hand (dataset discovery, letterboxing, detection metrics, the module graph, the EMA target, the training
loop, the experiment record); the research math (masking, the JEPA loss, targets, decode) stays plain
PyTorch, and the YOLO baseline stays with Ultralytics.

    python examples/visionlab_pilot.py --synthetic     # tiny generated images, no downloads: a smoke run
    python examples/visionlab_pilot.py                 # the real Kaggle drone dataset, full experiment

The notebook's section numbers are kept in the comments so the two can be read side by side.
"""
import argparse
import copy
import json
import os
import random
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # LESSONS: an outside script pins the repo root, or it may import an old installed copy

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import saturncube as sc

CONFIG = {
    "data_root": "",                    # a folder with images and YOLO/VOC/COCO labels; empty = Kaggle download
    "dataset_slug": "cybersimar08/drone-detection",
    "image_size": 256, "max_images": 1200, "val_frac": 0.15, "test_frac": 0.15,
    "seed": 0, "batch_size": 16,
    "jepa_width": 32, "jepa_stages": 3, "jepa_epochs": 12, "jepa_lr": 1e-3,
    "det_epochs": 15, "det_lr": 1e-3, "conf": 0.3,
    "degradations": ["clean", "blur", "noise", "low_light", "fog", "jpeg"], "degradation_severity": 2,
    "label_fractions": [1.0, 0.25],
    "results_dir": "results",
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)   # broadcasts over (B, 3, H, W) and (3, H, W)
STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def normalize(x):
    """(B, 3, H, W) images in [0, 1] -> ImageNet-normalized tensors (the dataset returns them unnormalized)."""
    return (x - MEAN) / STD


# ------------------------------------------------------------------ 1. dataset and splits (notebook 1.x)
def resolve_data_root(cfg):
    if cfg["data_root"]:
        return cfg["data_root"]
    import kagglehub
    return kagglehub.dataset_download(cfg["dataset_slug"])


def synthetic_dataset(cfg):
    """A few tiny images with YOLO labels on disk, so discovery and every later step run for real."""
    rng = np.random.default_rng(cfg["seed"])
    root = tempfile.mkdtemp(prefix="visionlab_")
    os.makedirs(os.path.join(root, "images"))
    os.makedirs(os.path.join(root, "labels"))
    for i in range(24):
        h, w = int(rng.integers(64, 129)), int(rng.integers(64, 129))
        cv2.imwrite(os.path.join(root, "images", "%02d.jpg" % i), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        lines = []
        for _ in range(int(rng.integers(0, 3))):
            cx, cy = rng.uniform(0.3, 0.7, 2)
            bw, bh = rng.uniform(0.1, 0.3, 2)
            lines.append("0 %.3f %.3f %.3f %.3f" % (cx, cy, bw, bh))
        open(os.path.join(root, "labels", "%02d.txt" % i), "w").write("\n".join(lines))
    open(os.path.join(root, "classes.txt"), "w").write("drone\n")
    return root


# ------------------------------------------------------------------ 2. preprocessing (notebook 2.0)
def degrade(img, kind="clean", severity=1):  # augmentations: OpenCV's, not SaturnCube's
    if kind == "clean":
        return img
    if kind == "blur":
        k = 3 + 2 * severity
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind == "noise":
        noise = np.random.default_rng(0).normal(0, 15 * severity, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if kind == "low_light":
        table = ((np.arange(256) / 255.0) ** (1.0 + 0.8 * severity) * 255).astype(np.uint8)
        return cv2.LUT(img, table)
    if kind == "fog":
        alpha = 0.25 * severity
        return cv2.addWeighted(img, 1 - alpha, np.full_like(img, 220), alpha, 0)
    if kind == "jpeg":
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, max(10, 60 - 20 * severity)])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    raise ValueError("unknown degradation %r" % (kind,))


def load_for_eval(rec, cfg, degradation="clean", severity=1):
    img = sc.vision_io.load_image(rec.image)
    shape = img.shape[:2]
    img, ratio, pad = sc.letterbox(degrade(img, degradation, severity), cfg["image_size"])
    x = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0)
    return normalize(x), ratio, pad, shape


# ------------------------------------------------------------------ 3. metrics (notebook 3.0)
def evaluate_predictions(gt, pred, thresholds=np.arange(0.5, 1.0, 0.05)):
    """mAP@0.5, mAP@0.5:0.95 and AP@0.75 from one sc.evaluate_detections per IoU threshold."""
    aps = np.array([sc.evaluate_detections(gt, pred, iou_thr=t)["map"] for t in thresholds], float)
    return {"mAP@0.5": float(aps[0]), "mAP@0.5:0.95": float(np.nanmean(aps)),
            "AP@0.75": float(aps[5]) if len(aps) > 5 else float("nan")}


# ------------------------------------------------------------------ 6. JEPA detector (notebook 6.0)
class SaturnEncoder(nn.Module):
    """The SaturnCube CNN trunk (sc.CNNNet.features) as a feature extractor."""

    def __init__(self, width=32, stages=3, in_channels=3):
        super().__init__()
        self.features = sc.CNNNet(in_channels=in_channels, d_out=2, width=width, stages=stages).features
        with torch.no_grad():
            probe = self.features(torch.zeros(1, in_channels, 64, 64))
        self.out_channels, self.stride = probe.shape[1], 64 // probe.shape[-1]

    def forward(self, x):
        return self.features(x)


class DetectorHead(nn.Module):
    def __init__(self, in_ch, hidden=128):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(in_ch, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.GELU(),
                                  nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.GELU())
        self.out = nn.Conv2d(hidden, 5, 1)  # objectness + 4 box values

    def forward(self, f):
        return self.out(self.trunk(f))


class Predictor(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ch + 1, 256, 1), nn.GELU(), nn.Conv2d(256, 256, 3, padding=1),
                                 nn.GELU(), nn.Conv2d(256, ch, 1))

    def forward(self, features_and_mask):
        return self.net(features_and_mask)


class JEPADetector(nn.Module):
    """The notebook's detector, with its four components as ModuleGraph slots and the target frozen."""

    def __init__(self, width=32, stages=3, size=256):
        super().__init__()
        encoder = SaturnEncoder(width, stages)
        self.parts = sc.ModuleGraph(encoder=encoder, target=copy.deepcopy(encoder),
                                    predictor=Predictor(encoder.out_channels), head=DetectorHead(encoder.out_channels))
        self.parts.freeze("target")
        self.size = size

    def jepa_loss(self, x, mask):  # the research math, unchanged from the notebook
        xm = x * (1.0 - F.interpolate(mask, size=x.shape[-2:], mode="nearest"))
        h = self.parts.encoder(xm)
        self.parts.target.eval()
        with torch.no_grad():
            t = self.parts.target(x)
        p = self.parts.predictor(torch.cat([h, mask], dim=1)).flatten(2).transpose(1, 2)
        t = t.flatten(2).transpose(1, 2).detach()
        p, t = F.layer_norm(p, (p.shape[-1],)), F.layer_norm(t, (t.shape[-1],))
        per = F.smooth_l1_loss(p, t, reduction="none").mean(-1)
        return (per * mask.flatten(2).transpose(1, 2).squeeze(-1)).sum() / mask.sum().clamp(min=1)

    def forward_detector(self, x):
        return self.parts.head(self.parts.encoder(x))


def block_mask(batch, grid, n_blocks=3, min_frac=0.12, max_frac=0.25, rng=None):
    rng = rng or np.random.default_rng(0)
    mask = torch.zeros(batch, 1, grid, grid)
    for b in range(batch):
        for _ in range(n_blocks):
            h, w = max(1, int(grid * rng.uniform(min_frac, max_frac))), max(1, int(grid * rng.uniform(min_frac, max_frac)))
            i, j = int(rng.integers(0, max(1, grid - h))), int(rng.integers(0, max(1, grid - w)))
            mask[b, 0, i:i + h, j:j + w] = 1
    return mask


def build_targets(boxes_list, grid, device):
    B = len(boxes_list)
    obj = torch.zeros(B, 1, grid, grid, device=device)
    tbox = torch.zeros(B, 4, grid, grid, device=device)
    pos = torch.zeros(B, 1, grid, grid, dtype=torch.bool, device=device)
    for b, boxes in enumerate(boxes_list):
        for x1, y1, x2, y2 in boxes.tolist():
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            j, i = min(int(cx * grid), grid - 1), min(int(cy * grid), grid - 1)
            obj[b, 0, i, j], pos[b, 0, i, j] = 1, True
            tbox[b, :, i, j] = torch.tensor([cx * grid - j, cy * grid - i, x2 - x1, y2 - y1], device=device)
    return obj, tbox, pos


def detection_loss(out, obj_t, box_t, pos, pos_weight=12.0, box_weight=2.0):
    bce = F.binary_cross_entropy_with_logits(out[:, 0:1], obj_t, pos_weight=torch.as_tensor(pos_weight, device=out.device))
    pred = torch.stack([out[:, 1].sigmoid(), out[:, 2].sigmoid(), out[:, 3].sigmoid(), out[:, 4].sigmoid()], dim=1)
    return bce + box_weight * (F.l1_loss(pred, box_t, reduction="none") * pos).sum() / pos.sum().clamp(min=1) / 4


@torch.no_grad()
def decode(out, conf=0.3, topk=64, iou_thr=0.5):
    B, _, G, _ = out.shape
    scores, indices = out[:, 0].sigmoid().flatten(1).topk(min(topk, G * G), dim=1)
    results = []
    for b in range(B):
        keep = scores[b] >= conf
        idx, s = indices[b][keep], scores[b][keep]
        if idx.numel() == 0:
            results.append(torch.zeros(0, 5))
            continue
        ii, jj = idx // G, idx % G
        tx, ty, tw, th = (out[b, k, ii, jj].sigmoid() for k in (1, 2, 3, 4))
        cx, cy = (jj + tx) / G, (ii + ty) / G
        boxes = torch.stack([cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2], dim=1).clamp(0, 1)
        kept = sc.nms(boxes.numpy(), s.numpy(), iou_thr=iou_thr)
        results.append(torch.cat([boxes[kept], s[kept, None]], dim=1))
    return results


# ------------------------------------------------------------------ training (notebook 6.0/6.1)
def train_jepa(model, records, cfg, verbose=False):
    loader = torch.utils.data.DataLoader(sc.DetectionDataset(records, cfg["image_size"]), batch_size=cfg["batch_size"],
                                         shuffle=True, collate_fn=sc.collate_images)
    trainer = sc.Trainer(model, optimizer=torch.optim.AdamW(model.parts.groups()),
                         clip_grad_norm=5.0, ema=sc.EMA(model.parts.encoder, model.parts.target, decay=0.99), seed=cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    def step(x):
        x = normalize(x)
        mask = block_mask(x.shape[0], x.shape[-1] // model.parts.encoder.stride, rng=rng)
        return {"loss": model.jepa_loss(x, mask)}

    trainer.fit(loader, step, epochs=cfg["jepa_epochs"], verbose=verbose)
    return trainer


def train_detector(model, records, cfg, verbose=False):
    loader = torch.utils.data.DataLoader(sc.DetectionDataset(records, cfg["image_size"], train=True), batch_size=cfg["batch_size"],
                                         shuffle=True, collate_fn=sc.collate_detection)
    groups = model.parts.groups(lrs={"head": cfg["det_lr"], "encoder": cfg["det_lr"] * 0.1})
    trainer = sc.Trainer(model, optimizer=torch.optim.AdamW(groups), clip_grad_norm=5.0, seed=cfg["seed"])

    def step(batch):
        x, boxes = batch
        out = model.forward_detector(normalize(x))
        obj, tb, pos = build_targets(boxes, out.shape[-1], x.device)
        return {"loss": detection_loss(out, obj, tb, pos)}

    trainer.fit(loader, step, epochs=cfg["det_epochs"], verbose=verbose)
    return trainer


@torch.no_grad()
def evaluate_detector(model, records, cfg, degradation="clean", severity=1):
    model.eval()
    gt, pred = {}, {}
    for k, rec in enumerate(records):
        x, ratio, pad, _ = load_for_eval(rec, cfg, degradation, severity)
        det = decode(model.forward_detector(x.unsqueeze(0)), conf=cfg["conf"])[0].cpu().numpy()
        if len(det):
            det[:, :4] = sc.unletterbox_boxes(det[:, :4] * cfg["image_size"], ratio, pad)
        gt[k], pred[k] = rec.boxes, det
    return evaluate_predictions(gt, pred)


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="The VisionLab JEPA detector on SaturnCube.")
    ap.add_argument("--synthetic", action="store_true", help="tiny generated images instead of the Kaggle dataset")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--epochs", type=int, default=None, help="override the JEPA and detector epochs")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args(argv)
    cfg = dict(CONFIG, data_root=args.data_root)
    if args.synthetic:
        cfg.update(max_images=None, batch_size=4, jepa_width=8, jepa_stages=2, image_size=64, jepa_epochs=2, det_epochs=2)
    if args.epochs is not None:
        cfg.update(jepa_epochs=args.epochs, det_epochs=args.epochs)
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    random.seed(cfg["seed"]), np.random.seed(cfg["seed"]), torch.manual_seed(cfg["seed"])
    out_dir = os.path.join(cfg["results_dir"], "synthetic" if args.synthetic else "real")
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()

    # 1. data: one discovery call and one split for every model
    root = synthetic_dataset(cfg) if args.synthetic else resolve_data_root(cfg)
    records, names = sc.discover_detection_dataset(root, limit=cfg["max_images"], seed=cfg["seed"])
    train_records, val_records, test_records = sc.split_records(records, cfg["val_frac"], cfg["test_frac"], seed=cfg["seed"])
    print("%d images | classes %s | train/val/test %d/%d/%d" % (len(records), names, len(train_records), len(val_records), len(test_records)))

    # 6. the JEPA detector: components in a graph, the target frozen, the loop from the Trainer
    model = JEPADetector(width=cfg["jepa_width"], stages=cfg["jepa_stages"], size=cfg["image_size"])
    sample = torch.zeros(1, 3, 64, 64)
    with torch.no_grad():
        features = model.parts.encoder(sample)
    model.parts.connect("encoder", "head").validate(
        {"encoder": sample, "target": sample, "head": features,
         "predictor": torch.zeros(1, model.parts.encoder.out_channels + 1, *features.shape[-2:])})
    print("trainable: %d of %d parameters" % (sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())))
    jepa = train_jepa(model, train_records, cfg)
    print("JEPA loss per epoch:", [round(v, 4) for v in jepa.history_["loss"]])

    # 6.1 detector fine-tuning at each label fraction, 7. robustness, all in one record
    results = {}
    for fraction in cfg["label_fractions"]:
        subset = train_records[:max(1, int(round(len(train_records) * fraction)))]
        trainer = train_detector(model, subset, cfg)
        results[fraction] = dict(evaluate_detector(model, test_records, cfg), loss=trainer.history_["loss"][-1])
        print("labels %.0f%%: %s" % (fraction * 100, {k: round(v, 3) for k, v in results[fraction].items()}))

    sweep = sc.Experiment("robustness", run=lambda condition, seed: evaluate_detector(model, test_records, cfg, condition, cfg["degradation_severity"]),
                          factors={"condition": cfg["degradations"]}, seeds=[0], metrics=["mAP@0.5", "mAP@0.5:0.95"])
    robustness = sweep.run()
    print(robustness.table())

    # 8. the record: versions, config and split hashes, seeds, results
    record = sc.manifest(config=cfg, seeds=[cfg["seed"]], metrics=["mAP@0.5"],
                         dataset={"root": os.path.basename(root), "split_hash": sc.split_hash([r.image for r in train_records], [r.image for r in test_records])},
                         extra={"results": results, "robustness": robustness.rows, "seconds": round(time.time() - started, 2)})
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, default=str)
    print("wrote", os.path.join(out_dir, "manifest.json"))


if __name__ == "__main__":
    main()
