# OpenCV

Optional integration: `pip install "saturncube[opencv]"` (the headless build, `opencv-python-headless`: no desktop windows are needed).

OpenCV reads and processes image data; SaturnCube integrates with it without depending on it. `import saturncube` never imports it, and a missing package raises an `ImportError` naming the extra.

```python
import saturncube as sc

images = sc.vision_io.load_images("dataset/images", size=(64, 64))      # (n, 64, 64, 3) uint8, RGB

folder = sc.vision_io.ImageFolder("dataset", image_size=(64, 64))         # one sub-folder per class
print(folder.report())
model = sc.CNN().fit(folder.to_cnn_input(), folder.y)                    # (n, C, H, W) float32 in [0, 1]
```

## API

- `load_image(path, size=None, color="RGB")`: one file as `(height, width[, channels])`; `size=(width, height)` resizes (OpenCV's order); `color` is `"RGB"`, `"BGR"` or `"GRAY"`. A missing, empty or unsupported file raises a `ValueError` naming the path.
- `load_images(source, size=None, color="RGB")`: a folder, a list of files or one file, stacked into one array.
- `resize(img, size)`, `to_float(images, scale=255.0)`.
- `ImageFolder(root, image_size=None, color="RGB", extensions=...)`: reads `root/<class>/*.png|jpg|...`; has `classes`, `X`, `y`, `paths`, `len()`, `report()` and `to_cnn_input()` (channels-first, scaled - what `sc.CNN` takes by default). Supported extensions: png, jpg, jpeg, bmp, tif, tiff, webp.

Video ingestion and frame extraction are deliberately not covered yet, and neither is augmentation: OpenCV decodes and processes, while a richer augmentation pipeline would be a separate integration (Albumentations is a candidate for a later milestone, not built).

## Verified and not verified

Verified on Windows, Python 3.14, OpenCV 5.1: loading, RGB/BGR/grayscale conversion, resizing, folder stacking, `ImageFolder` on a generated two-class dataset, `to_cnn_input` feeding `sc.CNN`, and clear errors for corrupt or empty input. Not verified: real-world datasets, other image formats in practice, and any platform besides this one.
