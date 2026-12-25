"""Detection helpers: annotation formats, letterboxing, splits, box operations and mAP."""
import numpy as np
import pytest
import torch

import saturncube as sc


def record(path, boxes, w=64, h=32):
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    return sc.DetectionRecord(path, boxes, np.zeros(len(boxes), np.int64), w, h)


def test_read_yolo_labels_scales_normalized_boxes_to_pixels(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 0.5 0.5 0.5 0.5\n1 0.25 0.25 0.1 0.2\nbroken line\n", encoding="utf-8")
    boxes, classes = sc.read_yolo_labels(path, width=200, height=100)
    assert boxes.shape == (2, 4) and classes.tolist() == [0, 1]
    assert np.allclose(boxes[0], [50, 25, 150, 75])


def test_read_voc_xml_reads_the_boxes_and_names(tmp_path):
    path = tmp_path / "a.xml"
    path.write_text("<annotation><object><name>drone</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>11</xmax>"
                    "<ymax>12</ymax></bndbox></object><object><name>bird</name><bndbox><xmin>5</xmin><ymin>5</ymin>"
                    "<xmax>8</xmax><ymax>9</ymax></bndbox></object></annotation>", encoding="utf-8")
    boxes, names = sc.read_voc_xml(path)
    assert names == ["drone", "bird"] and np.allclose(boxes, [[1, 2, 11, 12], [5, 5, 8, 9]])


def test_read_coco_json_maps_file_names_and_categories(tmp_path):
    path = tmp_path / "a.json"
    path.write_text('{"images": [{"id": 1, "file_name": "sub/a.jpg"}], "categories": [{"id": 3, "name": "drone"}],'
                    ' "annotations": [{"image_id": 1, "category_id": 3, "bbox": [10, 20, 5, 6]}]}', encoding="utf-8")
    out = sc.read_coco_json(path)
    boxes, names = out["a.jpg"]
    assert names == ["drone"] and np.allclose(boxes, [[10, 20, 15, 26]])


def test_discover_reads_a_yolo_tree_with_sizes_and_class_names(tmp_path):
    cv2 = pytest.importorskip("cv2")
    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for name in ("a.jpg", "b.jpg"):
        assert cv2.imwrite(str(root / "images" / name), np.zeros((32, 64, 3), np.uint8))
    (root / "labels" / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (root / "classes.txt").write_text("drone\nbird\n", encoding="utf-8")
    records, names = sc.discover_detection_dataset(root)
    assert [r.image.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for r in records] == ["a.jpg", "b.jpg"]
    assert all((r.width, r.height) == (64, 32) for r in records)
    a = next(r for r in records if r.image.endswith("a.jpg"))
    assert a.boxes.shape == (1, 4) and np.allclose(a.boxes[0], [16, 8, 48, 24])
    assert len(next(r for r in records if r.image.endswith("b.jpg")).boxes) == 0
    assert names == {0: "drone", 1: "bird"}
    assert len(sc.discover_detection_dataset(root, limit=1, seed=0)[0]) == 1
    with pytest.raises(ValueError, match="no images"):
        sc.discover_detection_dataset(tmp_path / "missing")


def test_letterbox_pads_and_its_box_transform_round_trips():
    pytest.importorskip("cv2")
    image = np.zeros((40, 80, 3), np.uint8)
    out, ratio, pad = sc.letterbox(image, 64)
    assert out.shape == (64, 64, 3) and ratio == 0.8 and pad == (0, 16)
    boxes = np.array([[0.0, 0.0, 80.0, 40.0], [10.0, 10.0, 20.0, 20.0]])
    assert np.allclose(sc.unletterbox_boxes(sc.letterbox_boxes(boxes, ratio, pad), ratio, pad), boxes)


def test_split_records_is_deterministic_and_keeps_positives_everywhere():
    records = [record("p%d" % i, [[0, 0, 4, 4]]) for i in range(10)] + [record("n%d" % i, []) for i in range(10)]
    train, val, test = sc.split_records(records, seed=0)
    assert (len(train), len(val), len(test)) == (12, 4, 4)
    assert all(any(len(r.boxes) for r in part) for part in (train, val, test))
    again = sc.split_records(records, seed=0)
    assert [r.image for r in train] == [r.image for r in again[0]]
    with pytest.raises(ValueError, match="val_frac"):
        sc.split_records(records, val_frac=0.6, test_frac=0.6)


def test_box_iou():
    iou = sc.box_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]])
    assert iou.shape == (1, 3)
    assert np.allclose(iou[0], [1.0, 25 / 175, 0.0])


def test_nms_keeps_the_best_of_overlapping_boxes():
    boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]]
    assert sc.nms(boxes, [0.9, 0.8, 0.7], iou_thr=0.5).tolist() == [0, 2]


def test_evaluate_detections_counts_matches_misses_and_false_positives():
    gt = {"a": [[0, 0, 10, 10], [20, 20, 30, 30]]}
    perfect = sc.evaluate_detections(gt, {"a": [[0, 0, 10, 10, 0.9], [20, 20, 30, 30, 0.8]]})
    assert perfect["map"] == pytest.approx(1.0) and perfect["recall"] == 1
    half = sc.evaluate_detections(gt, {"a": [[0, 0, 10, 10, 0.9]]})
    assert half["map"] == pytest.approx(0.5) and half["recall"] == 0.5
    wrong = sc.evaluate_detections(gt, {"a": [[40, 40, 50, 50, 0.9]], "other": [[0, 0, 1, 1, 0.5]]})
    assert wrong["map"] == 0 and wrong["precision"] == 0
    assert np.isnan(sc.evaluate_detections({}, {})["map"])


def test_detection_dataset_letterboxes_and_flips(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / "a.jpg")
    ramp = np.tile(np.arange(64, dtype=np.uint8), (32, 1))
    cv2.imwrite(path, np.stack([ramp] * 3, axis=-1))
    rec = record(path, [[10, 8, 20, 16]], w=64, h=32)
    x, boxes = sc.DetectionDataset([rec], size=64)[0]
    assert tuple(x.shape) == (3, 64, 64) and 0 <= float(x.min()) and float(x.max()) <= 1
    assert np.allclose(boxes.numpy(), sc.letterbox_boxes(rec.boxes, 1.0, (0, 16)) / 64)  # 32 rows -> 16 rows of padding
    monkeypatch.setattr(np.random, "random", lambda: 0.1)                               # force the mirror flip
    xf, flipped = sc.DetectionDataset([rec], size=64, train=True)[0]
    assert torch.equal(xf, x.flip(-1))
    assert np.allclose(flipped.numpy()[:, [0, 2]], 1 - boxes.numpy()[:, [2, 0]])


def test_collate_stacks_images_and_keeps_one_box_tensor_per_image():
    batch = [(torch.zeros(3, 4, 4), torch.zeros(2, 4)), (torch.ones(3, 4, 4), torch.zeros(0, 4))]
    x, boxes = sc.collate_detection(batch)
    assert tuple(x.shape) == (2, 3, 4, 4) and [len(b) for b in boxes] == [2, 0]
    assert tuple(sc.collate_images(batch).shape) == (2, 3, 4, 4)
