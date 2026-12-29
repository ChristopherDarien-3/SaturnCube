"""The scoring, sampling and box encoding of examples/visionlab_ppe.py (no downloads, no detector training)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))
ppe = pytest.importorskip("visionlab_ppe")

BOXES = np.array([[0.1, 0.2, 0.4, 0.9], [0.15, 0.2, 0.35, 0.3], [0.6, 0.5, 0.7, 0.52]])
CLASSES = np.array([0, 1, 7])
RECORDS = [("a.jpg", BOXES, CLASSES)]


def test_perfect_box_targets_decode_back_and_score_one():
    heat, value, mask = ppe.targets(BOXES, CLASSES, 64)
    logits = torch.where(mask == 1, 6.0, -9.0)
    rows = ppe.decode(logits, value, floor=0.5)
    result = ppe.score(RECORDS, {"a.jpg": rows})
    assert len(rows) == 3
    assert result["map50"] == result["precision"] == result["recall"] == 1.0


def test_the_right_box_with_the_wrong_class_does_not_count():
    wrong = np.column_stack([BOXES, np.ones(3), [1, 0, 8]])
    assert ppe.score(RECORDS, {"a.jpg": wrong})["map50"] == 0.0
    assert ppe.score(RECORDS, {})["recall"] == 0.0


def test_smaller_label_fractions_are_nested():
    records = list(range(100))
    small, large = ppe.subset(records, 0.1, seed=3), ppe.subset(records, 0.5, seed=3)
    assert len(small) == 10 and len(large) == 50 and set(small) <= set(large)


def test_saved_images_show_the_boxes_without_changing_the_predictions(tmp_path):
    cv2 = pytest.importorskip("cv2")
    source = str(tmp_path / "site.png")
    cv2.imwrite(source, np.zeros((100, 200, 3), np.uint8))
    prediction = np.array([[0.1, 0.2, 0.4, 0.9, 0.8, 0], [0.5, 0.5, 0.9, 0.9, 0.1, 1]], np.float32)
    before = prediction.copy()
    ppe.save_image(source, BOXES, CLASSES, prediction, str(tmp_path / "out"))
    assert cv2.imread(str(tmp_path / "out" / "site.jpg")).shape == (100, 400, 3)
    assert np.array_equal(prediction, before)
