"""sc.detectors: training, scoring and saving with a small stand-in backbone, and parity with the VisionLab script."""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

import saturncube as sc

cv2 = pytest.importorskip("cv2")


class Patches(nn.Module):
    embed_dim = 32

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 14, stride=14)

    def forward_features(self, x):
        return {"x_norm_patchtokens": self.conv(x).flatten(2).transpose(1, 2)}


def _records(folder):
    os.makedirs(folder / "images")
    os.makedirs(folder / "labels")
    image = np.zeros((112, 112, 3), np.uint8)
    image[20:70, 28:84] = 255  # centred left to right, so mirroring leaves the label in place
    cv2.imwrite(str(folder / "images" / "a.png"), image)
    (folder / "labels" / "a.txt").write_text("1 %f %f %f %f\n" % (56 / 112, 45 / 112, 56 / 112, 50 / 112))
    return sc.detectors.read_yolo_folder(str(folder / "images"), str(folder / "labels"))


def test_dino_preset_learns_scores_saves_and_loads(tmp_path):
    torch.manual_seed(0)
    records = _records(tmp_path)
    model = sc.detectors.DINO(["a", "b"], frozen=False, imgsz=112, device="cpu", backbone=Patches())
    model.fit(records, epochs=60, batch=1, lr=3e-3, backbone_lr=3e-3)
    assert model.history_["loss"][-1] < model.history_["loss"][0]
    result = model.evaluate(records)
    assert result["map50"] > 0.9 and list(result["ap50"]) == ["b"]
    model.save(str(tmp_path / "m.pt"))
    again = sc.detectors.DINO.load(str(tmp_path / "m.pt"), device="cpu", backbone=Patches())
    np.testing.assert_allclose(again.predict(records[0][0]), model.predict(records[0][0]), rtol=1e-5)


def test_presets_refuse_bad_input(tmp_path):
    with pytest.raises(ValueError, match="classes"):
        sc.detectors.DINO("person", backbone=Patches())
    with pytest.raises(ValueError, match="multiple of 14"):
        sc.detectors.DINO(["a"], imgsz=100, backbone=Patches())
    model = sc.detectors.DINO(["a"], imgsz=112, device="cpu", backbone=Patches())
    with pytest.raises(ValueError, match="class index"):
        model.fit(_records(tmp_path))


def test_the_dino_preset_computes_what_the_visionlab_script_computes():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))
    script = pytest.importorskip("visionlab_ppe")
    from saturncube.integrations import detectors
    boxes, classes = np.array([[0.1, 0.2, 0.4, 0.9], [0.6, 0.5, 0.7, 0.52]]), np.array([0, 7])
    ours, theirs = detectors._targets(boxes, classes, 9, 32), script.targets(boxes, classes, 32)
    for a, b in zip(ours, theirs):
        assert torch.equal(a, b)
    torch.manual_seed(0)
    output = (torch.randn(1, 9, 32, 32), torch.randn(1, 9, 4, 32, 32))
    batch = [t[None] for t in ours]
    assert torch.equal(detectors._loss(output, *batch), script.detection_loss(output, *batch))
    np.testing.assert_array_equal(detectors._decode(output[0][0], output[1][0]),
                                  script.decode(output[0][0], output[1][0]))
