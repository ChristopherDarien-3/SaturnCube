"""Detection data and metrics: the annotation formats, letterboxing, splits and mean average precision.

    records, names = discover_detection_dataset("dataset/")     # YOLO txt, Pascal VOC xml or COCO json
    train, val, test = split_records(records, seed=0)
    img, ratio, pad = letterbox(load_image(records[0].image), 256)
    keep = nms(boxes, scores, iou_thr=0.5)
    metrics = evaluate_detections(gt, pred)                      # {"map": ..., "precision": ..., "recall": ...}

Only numpy is required; images are read through the OpenCV integration (``pip install "saturncube[opencv]"``).
The map is class-agnostic and uses all-point interpolation, so it is comparable between runs of this function,
not to COCO's mAP.
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .integrations.opencv import EXTENSIONS, load_image, resize


@dataclass
class DetectionRecord:
    """One image and its annotations: boxes (N, 4) xyxy in pixels, classes (N,), and the image size."""
    image: str
    boxes: np.ndarray
    classes: np.ndarray
    width: int = 0
    height: int = 0


def _boxes(boxes):
    return np.asarray(boxes, np.float32).reshape(-1, 4)


def find_images(root, extensions=EXTENSIONS):
    """Every image under root, sorted (the OpenCV extensions by default)."""
    found = []
    for dirpath, dirnames, filenames in os.walk(os.fspath(root)):
        dirnames.sort()
        found += [os.path.join(dirpath, f) for f in sorted(filenames) if f.lower().endswith(tuple(extensions))]
    return found


def read_yolo_labels(path, width, height):
    """A YOLO label file -> (boxes (N, 4) xyxy in pixels, classes (N,)). A line with fewer than 5 numbers is skipped."""
    boxes, classes = [], []
    for line in open(path, encoding="utf-8").read().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, cx, cy, bw, bh = int(float(parts[0])), *map(float, parts[1:5])
        boxes.append([(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height])
        classes.append(c)
    return _boxes(boxes), np.asarray(classes, np.int64)


def read_voc_xml(path):
    """A Pascal VOC annotation file -> (boxes (N, 4) xyxy, class names as a list)."""
    root = ET.parse(os.fspath(path)).getroot()
    boxes, names = [], []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        if b is None:
            continue
        boxes.append([float(b.find("xmin").text), float(b.find("ymin").text),
                      float(b.find("xmax").text), float(b.find("ymax").text)])
        names.append((obj.find("name").text or "").strip())
    return _boxes(boxes), names


def read_coco_json(path):
    """A COCO annotation file -> {image file name: (boxes (N, 4) xyxy, class names)}."""
    data = json.loads(open(path, encoding="utf-8").read())
    categories = {c["id"]: str(c.get("name", c["id"])) for c in data.get("categories", [])}
    names = {im["id"]: os.path.basename(im.get("file_name", "")) for im in data.get("images", [])}
    out = {name: ([], []) for name in names.values()}
    for ann in data.get("annotations", []):
        entry = out.get(names.get(ann.get("image_id")))
        if entry is None:
            continue
        x, y, w, h = ann["bbox"]
        entry[0].append([x, y, x + w, y + h])
        entry[1].append(categories.get(ann.get("category_id"), str(ann.get("category_id"))))
    return {k: (_boxes(v[0]), v[1]) for k, v in out.items()}


def _label_path(image, root):
    """The YOLO label file for an image: root/images/x.jpg -> root/labels/x.txt, or x.txt beside it."""
    parts = list(os.path.relpath(image, root).split(os.sep))
    for k in range(len(parts) - 1, -1, -1):
        if parts[k].lower() in ("images", "image", "imgs"):
            candidate = os.path.join(root, *parts[:k], "labels", *parts[k + 1:])
            candidate = os.path.splitext(candidate)[0] + ".txt"
            if os.path.exists(candidate):
                return candidate
    for candidate in (os.path.splitext(image)[0] + ".txt", os.path.join(os.path.dirname(image), os.path.splitext(os.path.basename(image))[0] + ".txt")):
        if os.path.exists(candidate):
            return candidate
    return None


def discover_detection_dataset(root, limit=None, seed=0):
    """Walk a dataset tree and return (records, class names).

    Reads YOLO txt, Pascal VOC xml and COCO json annotations wherever they sit relative to the images.
    Classes keep the dataset's own ids; names come from the annotations, or from a classes.txt when there is
    one and nothing named them. ``limit`` samples that many images first (seeded), so a huge dataset stays
    cheap to inspect. Each image is read once, for its size and to clip the boxes.
    """
    root = os.fspath(root)
    images = find_images(root)
    if not images:
        raise ValueError("no images under %r (looked for %s)" % (root, ", ".join(EXTENSIONS)))
    if limit and len(images) > limit:
        rng = np.random.default_rng(seed)
        images = [images[i] for i in rng.permutation(len(images))[:limit]]
    coco, voc = {}, {}
    for dirpath, dirnames, filenames in os.walk(root):
        for f in sorted(filenames):
            path = os.path.join(dirpath, f)
            if f.endswith(".json"):
                try:
                    coco.update(read_coco_json(path))
                except (ValueError, KeyError, TypeError):
                    pass                        # not a COCO file
            elif f.endswith(".xml"):
                voc.setdefault(os.path.splitext(f)[0], path)
    name_to_id, records = {}, []
    for path in images:
        img = load_image(path)
        h, w = img.shape[:2]
        boxes, classes = _boxes([]), np.zeros(0, np.int64)
        base = os.path.basename(path)
        label = _label_path(path, root)
        if base in coco:
            boxes, names = coco[base]
            classes = np.array([name_to_id.setdefault(n, len(name_to_id)) for n in names], np.int64)
        elif label is not None:
            boxes, classes = read_yolo_labels(label, w, h)
        elif os.path.splitext(base)[0] in voc:
            boxes, names = read_voc_xml(voc[os.path.splitext(base)[0]])
            classes = np.array([name_to_id.setdefault(n, len(name_to_id)) for n in names], np.int64)
        if len(boxes):
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, classes = boxes[keep], classes[keep]
        records.append(DetectionRecord(path, boxes, classes, w, h))
    if not name_to_id:
        for dirpath, dirnames, filenames in os.walk(root):
            if "classes.txt" in filenames:
                lines = [x.strip() for x in open(os.path.join(dirpath, "classes.txt"), encoding="utf-8") if x.strip()]
                name_to_id = {n: i for i, n in enumerate(lines)}
                break
    return records, {i: n for n, i in name_to_id.items()}


def split_records(records, val_frac=0.15, test_frac=0.15, seed=0, stratify=True):
    """Image-level split, deterministic: (train, val, test).

    With stratify (the default) images with and without boxes are split separately, so both kinds appear in
    every part; otherwise the whole list is shuffled once.
    """
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in [0, 1) and sum to less than 1")
    rng = np.random.default_rng(seed)
    groups = [[r for r in records if len(r.boxes)], [r for r in records if not len(r.boxes)]] if stratify else [list(records)]
    parts = [[], [], []]
    for group in groups:
        order = rng.permutation(len(group))
        n_test, n_val = int(round(len(group) * test_frac)), int(round(len(group) * val_frac))
        test, val, train = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]
        for k, idx in enumerate((train, val, test)):
            parts[k].extend(group[i] for i in idx)
    return tuple(parts)


def letterbox(image, size, color=114):
    """Resize keeping the aspect ratio and pad to (size, size): (image, ratio, (pad_x, pad_y)).

    The boxes of the original image map with ``letterbox_boxes(boxes, ratio, pad)``; a prediction in the
    letterboxed image maps back with ``unletterbox_boxes``.
    """
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    new_h, new_w = int(round(h * ratio)), int(round(w * ratio))
    resized = resize(image, (new_w, new_h))                  # vision_io sizes are (width, height)
    pad_y, pad_x = (size - new_h) // 2, (size - new_w) // 2
    out = np.full((size, size) + image.shape[2:], color, dtype=image.dtype)
    out[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return out, ratio, (pad_x, pad_y)


def letterbox_boxes(boxes, ratio, pad):
    """Boxes (N, 4) xyxy from the original image into the letterboxed one."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * ratio + pad[0]
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * ratio + pad[1]
    return boxes


def unletterbox_boxes(boxes, ratio, pad):
    """Boxes (N, 4) xyxy from the letterboxed image back into the original one."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / ratio
    return boxes


class DetectionDataset:
    """Images and boxes from DetectionRecords, letterboxed to `size`.

    ``dataset[i]`` is ``(image, boxes)``: a float32 (C, size, size) RGB image in [0, 1] and (N, 4) xyxy boxes
    normalized to [0, 1]. ``train=True`` mirrors half the images at random (numpy's RNG), boxes included.
    Normalize the image for your model yourself; the boxes are already in the model's [0, 1] space.
    Usable directly as a torch Dataset (it defines __len__ and __getitem__).
    """

    def __init__(self, records, size=256, train=False):
        self.records, self.size, self.train = list(records), int(size), bool(train)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        import torch
        rec = self.records[i]
        img, ratio, pad = letterbox(load_image(rec.image), self.size)
        boxes = letterbox_boxes(rec.boxes, ratio, pad) / self.size
        if self.train and np.random.random() < 0.5:
            img = img[:, ::-1]
            if len(boxes):
                boxes[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]
        x = np.ascontiguousarray(img.transpose(2, 0, 1)).astype(np.float32) / 255.0
        return torch.from_numpy(x), torch.from_numpy(boxes.astype(np.float32))


def collate_detection(batch):
    """For a DataLoader over DetectionDataset: stack the images, keep one box tensor per image."""
    import torch
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def collate_images(batch):
    """For a DataLoader over DetectionDataset: stack the images only (self-supervised training)."""
    import torch
    return torch.stack([b[0] for b in batch])


def box_iou(a, b):
    """Pairwise IoU between two sets of xyxy boxes, (M, 4) and (N, 4) -> (M, N)."""
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: np.clip(z[:, 2] - z[:, 0], 0, None) * np.clip(z[:, 3] - z[:, 1], 0, None)
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-12)


def nms(boxes, scores, iou_thr=0.5):
    """Indices of the boxes to keep (greedy: highest score first, then drop anything overlapping it)."""
    boxes, scores = np.asarray(boxes, np.float64).reshape(-1, 4), np.asarray(scores, np.float64)
    order, keep = np.argsort(-scores, kind="stable"), []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size > 1:
            order = order[1:][box_iou(boxes[i:i + 1], boxes[order[1:]])[0] <= iou_thr]
        else:
            break
    return np.asarray(keep, int)


def evaluate_detections(gt, pred, iou_thr=0.5):
    """Class-agnostic mean average precision by greedy matching at an IoU threshold.

    gt:   {image key: (N, 4) xyxy boxes}
    pred: {image key: (M, 5) rows x1, y1, x2, y2, score}
    Returns {"map", "precision", "recall"}; map is nan when there is nothing to find. Predictions for an
    image that is not in gt count as false positives.
    """
    scores, hits, n_positives = [], [], 0
    for key, gt_boxes in gt.items():
        gt_boxes = np.asarray(gt_boxes, np.float64).reshape(-1, 4)
        n_positives += len(gt_boxes)
        p = np.asarray(pred.get(key, np.zeros((0, 5))), np.float64).reshape(-1, 5)
        p = p[np.argsort(-p[:, 4], kind="stable")]
        matched = np.zeros(len(gt_boxes), bool)
        for row in p:
            ious = box_iou(row[None, :4], gt_boxes)[0] if len(gt_boxes) else np.zeros(0)
            ious[matched] = -1.0
            best = int(np.argmax(ious)) if ious.size else -1
            hit = best >= 0 and ious[best] >= iou_thr
            if hit:
                matched[best] = True
            scores.append(row[4])
            hits.append(bool(hit))
    if n_positives == 0:
        return {"map": float("nan"), "precision": float("nan"), "recall": float("nan")}
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.cumsum(np.asarray(hits, bool)[order])
    fp = np.cumsum(~np.asarray(hits, bool)[order])
    recall, precision = tp / n_positives, tp / np.maximum(tp + fp, 1)
    mrec, mpre = np.concatenate([[0.0], recall, [1.0]]), np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]           # precision envelope: all-point interpolation
    return {"map": float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:])),
            "precision": float(precision[-1]) if len(precision) else 0.0,
            "recall": float(recall[-1]) if len(recall) else 0.0}
