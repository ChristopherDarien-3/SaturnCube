"""OpenCV integration (optional, ``pip install "saturncube[opencv]"``): turn image files and folders into arrays.

    import saturncube as sc
    images = sc.vision_io.load_images("dataset/images", size=(64, 64))       # (n, H, W, 3) uint8, RGB
    folder = sc.vision_io.ImageFolder("dataset", image_size=(64, 64))
    folder.classes, print(folder.report())
    model.fit(folder.to_cnn_input(), folder.y)                                # (n, C, H, W) for sc.CNN

``opencv-python-headless`` is imported only when one of these is used (the headless build: no desktop GUI
needed). Sizes are OpenCV's ``(width, height)``. Video reading is deliberately not covered yet.
"""
from __future__ import annotations

import os

import numpy as np

from . import optional_import

EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
COLORS = ("RGB", "BGR", "GRAY")


def _cv():
    return optional_import("cv2", "opencv", "reading and processing images")


def _to_color(cv, img, color):
    """An image as read by OpenCV (gray, BGR or BGRA) -> the requested color order."""
    if color not in COLORS:
        raise ValueError("color must be one of %s, got %r" % (", ".join(map(repr, COLORS)), color))
    if img.ndim == 2:  # already grayscale
        if color == "GRAY":
            return img
        return cv.cvtColor(img, cv.COLOR_GRAY2RGB if color == "RGB" else cv.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # drop the alpha channel for the color conversions
        img = cv.cvtColor(img, cv.COLOR_BGRA2BGR)
    if color == "GRAY":
        return cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    return cv.cvtColor(img, cv.COLOR_BGR2RGB) if color == "RGB" else img


def resize(img, size):
    """Resize to size=(width, height) (area interpolation when shrinking, linear when growing)."""
    cv, w, h = _cv(), img.shape[1], img.shape[0]
    tw, th = size
    shrinking = tw * th < w * h
    return cv.resize(img, (int(tw), int(th)), interpolation=cv.INTER_AREA if shrinking else cv.INTER_LINEAR)


def load_image(path, size=None, color="RGB"):
    """Read one image file as an array (height, width[, channels]); size=(width, height) resizes it.
    A missing, empty or unsupported file raises a ValueError naming the path."""
    cv = _cv()
    raw = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("%s could not be read as an image: it is missing, empty, or not an image format OpenCV knows" % path)
    img = _to_color(cv, raw, color)
    return resize(img, size) if size is not None else img


def _image_paths(source):
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if os.path.isdir(path):
            return sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(EXTENSIONS))
        return [path]
    return sorted(os.fspath(p) for p in source)


def load_images(source, size=None, color="RGB"):
    """Read a folder, a list of files or one file into a stacked array (n, H, W[, C]). An empty folder raises."""
    paths = _image_paths(source)
    if not paths:
        raise ValueError("no image files found in %r (looked for %s)" % (source, ", ".join(EXTENSIONS)))
    return np.stack([load_image(p, size, color) for p in paths])


def to_float(images, scale=255.0):
    """uint8 images -> float32 in [0, 1] (divide by scale); already-float input is returned as float32."""
    images = np.asarray(images)
    return (images.astype(np.float32) / float(scale)) if images.dtype == np.uint8 else images.astype(np.float32)


class ImageFolder:
    """One sub-folder per class: ``root/spam/*.png``, ``root/ham/*.jpg``, ...

        folder = ImageFolder("dataset", image_size=(64, 64), color="RGB")
        folder.classes            # ['ham', 'spam'] (sorted folder names)
        folder.X                  # (n, H, W, C) uint8
        folder.y                  # (n,) class indices into classes
        folder.to_cnn_input()     # (n, C, H, W) float32 in [0, 1] for sc.CNN
        print(folder.report())    # counts per class and the array shape
    """

    def __init__(self, root, image_size=None, color="RGB", extensions=EXTENSIONS):
        root = os.fspath(root)
        if not os.path.isdir(root):
            raise ValueError("%r is not a directory" % root)
        classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        paths, labels = [], []
        for ci, name in enumerate(classes):
            for f in sorted(os.listdir(os.path.join(root, name))):
                if f.lower().endswith(tuple(extensions)):
                    paths.append(os.path.join(root, name, f))
                    labels.append(ci)
        if not paths:
            raise ValueError("%r has no class sub-folders with images (looked for %s)" % (root, ", ".join(extensions)))
        self.root, self.classes, self.paths, self.y = root, classes, paths, np.asarray(labels)
        self.X = np.stack([load_image(p, image_size, color) for p in paths])

    def __len__(self):
        return len(self.paths)

    def __repr__(self):
        return "ImageFolder(%r, %d images, %d classes, shape %s)" % (self.root, len(self), len(self.classes), self.X.shape)

    def report(self):
        """Aligned text: one line per class and the array shape, dtype and value range."""
        lines = ["ImageFolder: %d images from %r" % (len(self), self.root), "shape %s, dtype %s, values %s..%s"
                 % (self.X.shape, self.X.dtype, self.X.min(), self.X.max())]
        for ci, name in enumerate(self.classes):
            lines.append("%-20s %d" % (name, int((self.y == ci).sum())))
        return "\n".join(lines)

    def to_cnn_input(self):
        """(n, C, H, W) float32 in [0, 1] - what sc.CNN takes by default (grayscale (n, H, W) stays 3-D)."""
        X = to_float(self.X)
        if X.ndim == 3:
            return X
        return np.ascontiguousarray(X.transpose(0, 3, 1, 2))
