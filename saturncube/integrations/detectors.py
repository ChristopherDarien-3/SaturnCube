"""Preset object detectors: YOLOv8n through Ultralytics, and a DINOv2 backbone with a small centre-point head.

    import saturncube as sc
    train = sc.detectors.read_yolo_folder("data/images/train", "data/labels/train")
    model = sc.detectors.DINO(["person", "helmet"])        # or sc.detectors.YOLO([...])
    model.fit(train, epochs=50)
    boxes = model.predict("photo.jpg")                     # rows: x1, y1, x2, y2 (0..1), score, class index
    print(model.evaluate(train)["map50"])

Records are (image path, boxes as an (N, 4) array of normalized x1, y1, x2, y2, class indices (N,)). Images need
``saturncube[opencv]``. ``YOLO`` also needs ``pip install ultralytics``, which is licensed AGPL-3.0: check that this
suits your project. ``DINO`` downloads DINOv2 code and weights through ``torch.hub`` the first time.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..detection import evaluate_detections, find_images, letterbox, letterbox_boxes, nms, read_yolo_labels
from ..trainer import Trainer
from . import opencv, optional_import

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_yolo_folder(images, labels):
    """Records from a folder of images and a folder of YOLO .txt files with the same names."""
    records = []
    for path in find_images(images):
        height, width = opencv.load_image(path).shape[:2]
        boxes, classes = read_yolo_labels(os.path.join(labels, os.path.splitext(os.path.basename(path))[0] + ".txt"),
                                          width, height)
        records.append((os.path.abspath(path), boxes / [width, height, width, height], classes))
    if not records:
        raise ValueError("no images in %s" % images)
    return records


class _Preset:
    def __init__(self, classes, imgsz, stride, device):
        if isinstance(classes, str) or not classes:
            raise ValueError("classes must be a non-empty list of class names")
        if imgsz % stride:
            raise ValueError("imgsz must be a multiple of %d, got %d" % (stride, imgsz))
        self.classes, self.imgsz = list(classes), imgsz
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _check(self, records):
        if not records:
            raise ValueError("no records")
        for path, _, classes in records:
            if len(classes) and not (0 <= min(classes) and max(classes) < len(self.classes)):
                raise ValueError("%s has a class index outside 0..%d" % (path, len(self.classes) - 1))

    def evaluate(self, records, conf=0.25):
        """mAP@0.5 averaged over the classes present, precision and recall of boxes scoring >= conf, and AP per class.
        This is SaturnCube's scorer, not COCO mAP."""
        self._check(records)
        predictions = {path: self.predict(path) for path, _, _ in records}
        ap, hits, predicted, total = {}, 0.0, 0, 0
        for c, name in enumerate(self.classes):
            truth = {path: boxes[labels == c] for path, boxes, labels in records}
            n = sum(len(v) for v in truth.values())
            if not n:
                continue
            mine = {path: p[p[:, 5] == c][:, :5] for path, p in predictions.items()}
            ap[name] = evaluate_detections(truth, mine)["map"]
            confident = {path: p[p[:, 4] >= conf] for path, p in mine.items()}
            count = sum(len(p) for p in confident.values())
            if count:
                hits += evaluate_detections(truth, confident)["recall"] * n
            predicted, total = predicted + count, total + n
        if not total:
            raise ValueError("the records have no boxes to score against")
        return {"map50": float(np.mean(list(ap.values()))), "precision": hits / predicted if predicted else 0.0,
                "recall": hits / total, "ap50": ap}


class YOLO(_Preset):
    """YOLOv8n from Ultralytics. weights="yolov8n.pt" starts from COCO, "yolov8n.yaml" from random weights, or give
    the path of a trained .pt file."""

    def __init__(self, classes, weights="yolov8n.pt", imgsz=448, device=None):
        super().__init__(classes, imgsz, 32, device)
        # not declared as a saturncube extra: Ultralytics' licence is the user's choice to make
        try:
            import ultralytics
        except ImportError as e:
            raise ImportError("Ultralytics is needed for sc.detectors.YOLO (AGPL-3.0). Install it with: "
                              "pip install ultralytics \"saturncube[opencv]\"") from e
        self._factory = ultralytics.YOLO
        self.model = self._factory(weights)

    def fit(self, records, epochs=50, batch=8, seed=0, out_dir="runs/yolo", **options):
        """Train on `records`. `options` go to Ultralytics' train(). No validation set is used; the last weights stay."""
        self._check(records)
        os.makedirs(out_dir, exist_ok=True)
        listing, config = os.path.join(out_dir, "train.txt"), os.path.join(out_dir, "data.yaml")
        with open(listing, "w", encoding="utf-8") as f:
            f.write("\n".join(path for path, _, _ in records))
        with open(config, "w", encoding="utf-8") as f:  # JSON is valid YAML; "val" is required by Ultralytics
            json.dump({"train": os.path.abspath(listing), "val": os.path.abspath(listing), "names": self.classes}, f)
        settings = dict(data=config, epochs=epochs, batch=batch, seed=seed, imgsz=self.imgsz, device=self.device,
                        project=os.path.abspath(out_dir), name="train", exist_ok=True, val=False, plots=False)
        settings.update(options)
        self.model.train(**settings)
        self.model = self._factory(str(self.model.trainer.last))
        return self

    def predict(self, image):
        """image: a path or an RGB uint8 array. Returns (M, 6) rows x1, y1, x2, y2 (0..1), score, class index."""
        if isinstance(image, (str, os.PathLike)):
            image = opencv.load_image(image)
        out = self.model.predict(image[:, :, ::-1], conf=0.001, iou=0.5, max_det=100, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]  # Ultralytics takes BGR arrays
        if len(out.names) != len(self.classes):
            raise ValueError("these weights know %d classes, not %d: call fit() first" % (len(out.names), len(self.classes)))
        b = out.boxes
        return np.concatenate([b.xyxyn.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1)


class _Head(nn.Module):
    """Patch features upsampled twice, then per class a centre heatmap and (dx, dy, log w, log h) for each cell."""

    def __init__(self, backbone, frozen, n_classes, width):
        super().__init__()
        self.backbone, self.frozen, self.n_classes, self.width = backbone, frozen, n_classes, width
        backbone.requires_grad_(not frozen)
        self.neck = nn.Sequential(nn.ConvTranspose2d(width, 128, 2, 2), nn.GroupNorm(8, 128), nn.GELU(),
                                  nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU())
        self.heat = nn.Conv2d(128, n_classes, 1)
        self.box = nn.Conv2d(128, 4 * n_classes, 1)
        nn.init.constant_(self.heat.bias, -4.6)

    def forward(self, x):
        grid = x.shape[-1] // 14
        if self.frozen:
            self.backbone.eval()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        features = self.neck(tokens.transpose(1, 2).reshape(len(x), self.width, grid, grid))
        side = features.shape[-1]
        return self.heat(features), self.box(features).view(len(x), self.n_classes, 4, side, side)


def _targets(boxes, classes, n_classes, side):
    heat = torch.zeros(n_classes, side, side)
    value, mask = torch.zeros(n_classes, 4, side, side), torch.zeros(n_classes, side, side)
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


def _loss(output, heat, value, mask):
    logits, boxes = output
    p = logits.sigmoid()
    focal = -(F.logsigmoid(logits) * (1 - p) ** 2 * mask
              + F.logsigmoid(-logits) * p ** 2 * (1 - heat) ** 4 * (1 - mask)).sum()
    return (focal + ((boxes - value).abs() * mask.unsqueeze(2)).sum()) / mask.sum().clamp(min=1)


def _decode(logits, boxes, floor=0.001, top=100):
    side = logits.shape[-1]
    p = logits.sigmoid()
    scores, index = (p * (F.max_pool2d(p[None], 3, 1, 1)[0] == p)).flatten().topk(min(top, p.numel()))
    keep = scores >= floor
    scores, index = scores[keep], index[keep]
    c, rest = index // (side * side), index % (side * side)
    i, j = rest // side, rest % side
    dx, dy, lw, lh = boxes[c, :, i, j].unbind(1)
    cx, cy, w, h = j + dx, i + dy, lw.clamp(max=8).exp(), lh.clamp(max=8).exp()
    rows = torch.stack([(cx - w / 2) / side, (cy - h / 2) / side, (cx + w / 2) / side, (cy + h / 2) / side,
                        scores, c.float()], 1).cpu().numpy()
    kept = []
    for k in np.unique(rows[:, 5]):
        group = rows[rows[:, 5] == k]
        kept.append(group[nms(group[:, :4], group[:, 4])])
    return np.concatenate(kept) if kept else np.zeros((0, 6))


class DINO(_Preset):
    """A DINOv2 backbone with a small detection head. frozen=True trains only the head; frozen=False also fine-tunes
    the backbone at a lower rate. `backbone` replaces the torch.hub model with your own module: it needs `embed_dim`
    and `forward_features(x)["x_norm_patchtokens"]` with 14-pixel patches."""

    def __init__(self, classes, frozen=True, model="dinov2_vits14", imgsz=448, device=None, backbone=None):
        super().__init__(classes, imgsz, 14, device)
        self.model_name, self.frozen = model, frozen
        if backbone is None:
            backbone = torch.hub.load("facebookresearch/dinov2", model, trust_repo=True)
        self.net = _Head(backbone, frozen, len(self.classes), backbone.embed_dim).to(self.device)

    def _prepare(self, image):
        boxed, ratio, pad = letterbox(image, self.imgsz)
        return ((boxed.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1), ratio, pad

    def fit(self, records, epochs=50, batch=8, seed=0, lr=1e-3, backbone_lr=1e-5):
        """Train on `records`, mirroring images at random. Call torch.manual_seed before building the model to make
        the head's starting weights repeatable."""
        self._check(records)
        side = 2 * (self.imgsz // 14)
        images = {path: opencv.load_image(path) for path, _, _ in records}
        rng = np.random.default_rng(seed)

        def batches():
            order = rng.permutation(len(records))
            for start in range(0, len(order), batch):
                rows = []
                for index in order[start:start + batch]:
                    path, boxes, classes = records[index]
                    image = images[path]
                    height, width = image.shape[:2]
                    if rng.random() < 0.5:
                        image = image[:, ::-1].copy()
                        boxes = np.stack([1 - boxes[:, 2], boxes[:, 1], 1 - boxes[:, 0], boxes[:, 3]], 1)
                    x, ratio, pad = self._prepare(image)
                    placed = letterbox_boxes(boxes * [width, height, width, height], ratio, pad) / self.imgsz
                    rows.append((torch.from_numpy(x),) + _targets(placed, classes, len(self.classes), side))
                yield tuple(torch.stack(column).to(self.device) for column in zip(*rows))

        groups = [{"params": [p for n, p in self.net.named_parameters() if not n.startswith("backbone")], "lr": lr}]
        if not self.frozen:
            groups.append({"params": list(self.net.backbone.parameters()), "lr": backbone_lr})
        trainer = Trainer(self.net, torch.optim.AdamW(groups, weight_decay=0.05), device=self.device)
        trainer.fit(batches, lambda b: {"loss": _loss(self.net(b[0]), b[1], b[2], b[3])}, epochs=epochs)
        self.history_ = trainer.history_
        return self

    def predict(self, image):
        """image: a path or an RGB uint8 array. Returns (M, 6) rows x1, y1, x2, y2 (0..1), score, class index."""
        if isinstance(image, (str, os.PathLike)):
            image = opencv.load_image(image)
        self.net.eval()
        x, ratio, pad = self._prepare(image)
        with torch.no_grad():
            logits, boxes = self.net(torch.from_numpy(x)[None].to(self.device))
        rows = _decode(logits[0], boxes[0])
        height, width = image.shape[:2]
        rows[:, :4] = np.clip((rows[:, :4] * self.imgsz - np.tile(pad, 2)) / ratio / [width, height, width, height], 0, 1)
        return rows

    def save(self, path):
        """Write the settings and the trained weights (without the backbone when it is frozen)."""
        state = {k: v for k, v in self.net.state_dict().items() if not (self.frozen and k.startswith("backbone."))}
        torch.save({"classes": self.classes, "frozen": self.frozen, "model": self.model_name, "imgsz": self.imgsz,
                    "state": state}, path)

    @classmethod
    def load(cls, path, device=None, backbone=None):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(saved["classes"], saved["frozen"], saved["model"], saved["imgsz"], device, backbone)
        missing, unexpected = model.net.load_state_dict(saved["state"], strict=False)
        missing = [k for k in missing if not (saved["frozen"] and k.startswith("backbone."))]
        if missing or unexpected:
            raise ValueError("the checkpoint does not match this model: %s" % (missing + unexpected)[:5])
        return model
