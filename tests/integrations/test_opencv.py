"""The OpenCV integration: loading, color conversion, resizing, ImageFolder and CNN input."""
import numpy as np
import pytest

import saturncube as sc
from saturncube.integrations import opencv as vio

cv2 = pytest.importorskip("cv2")


def dataset(root, n_per_class=6, size=12, seed=0):
    r = np.random.default_rng(seed)
    for ci, name in enumerate(("cats", "dogs")):
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(n_per_class):
            img = r.integers(0, 256, (size, size, 3), dtype=np.uint8)
            img[:4, :4, ci] = 255                       # a class-dependent mark
            cv2.imwrite(str(folder / ("%d.png" % i)), img)
    return root


def test_load_image_converts_colors_and_resizes(tmp_path):
    bgr = np.zeros((10, 20, 3), np.uint8)
    bgr[..., 2] = 255                                  # pure red in OpenCV's BGR order
    path = str(tmp_path / "red.png")
    cv2.imwrite(path, bgr)
    rgb = vio.load_image(path)
    assert rgb.shape == (10, 20, 3) and tuple(rgb[0, 0]) == (255, 0, 0)
    assert tuple(vio.load_image(path, color="BGR")[0, 0]) == (0, 0, 255)
    gray = vio.load_image(path, color="GRAY")
    assert gray.ndim == 2 and gray.shape == (10, 20)
    assert vio.load_image(path, size=(8, 5)).shape == (5, 8, 3)      # (width, height)


def test_a_corrupt_or_missing_file_says_which_path(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_text("this is not an image")
    with pytest.raises(ValueError, match="bad.png could not be read as an image"):
        vio.load_image(bad)
    with pytest.raises(ValueError, match="missing.png could not be read"):
        vio.load_image(tmp_path / "missing.png")


def test_load_images_stacks_a_folder_and_refuses_an_empty_one(tmp_path):
    root = dataset(tmp_path / "imgs", n_per_class=3)
    X = vio.load_images(root / "cats", size=(6, 6))          # one folder of images
    assert X.shape == (3, 6, 6, 3) and X.dtype == np.uint8
    assert vio.load_images([p for p in sorted(root.glob("*/*.png"))][:2]).shape == (2, 12, 12, 3)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no image files"):
        vio.load_images(empty)


def test_image_folder_sorts_classes_reports_and_builds_cnn_input(tmp_path):
    folder = vio.ImageFolder(dataset(tmp_path / "data"), image_size=(8, 8))
    assert folder.classes == ["cats", "dogs"] and len(folder) == 12
    assert folder.y.tolist() == [0] * 6 + [1] * 6
    assert folder.X.shape == (12, 8, 8, 3)
    text = folder.report()
    assert "cats" in text and "dogs" in text and "(12, 8, 8, 3)" in text
    Xc = folder.to_cnn_input()
    assert Xc.shape == (12, 3, 8, 8) and Xc.dtype == np.float32 and 0 <= Xc.min() and Xc.max() <= 1
    m = sc.CNN(width=4, stages=1, epochs=2, seed=0).fit(Xc, folder.y)
    assert set(m.predict(Xc)) <= {0, 1}


def test_to_float_and_invalid_color(tmp_path):
    x = np.array([[[0, 128, 255]]], np.uint8)
    assert np.allclose(vio.to_float(x), x / 255.0) and vio.to_float(x).dtype == np.float32
    assert vio.to_float(np.ones((2, 2), np.float64)).dtype == np.float32
    path = str(tmp_path / "x.png")
    cv2.imwrite(path, np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError, match="color must be"):
        vio.load_image(path, color="CMYK")
