# Tutorial 2: Comparing architectures

**Time:** about 30 seconds on a single CPU core. **You need:** SaturnCube and `scikit-learn` (`pip install scikit-learn`),
whose bundled digits dataset this page uses, so nothing is downloaded.

The point of SaturnCube is that switching architecture is a one-word change, and that comparing them is one call.
You will compare three kinds of network on 1,797 pictures of handwritten digits, and learn how to read the result.

## 1. The data

Each digit is an 8x8 picture. The same pixels can be given as a flat row of 64 numbers (for vector models) or as an 8x8
image (for image models).

```python
import numpy as np
import saturncube as sc
from sklearn.datasets import load_digits

digits = load_digits()
X_flat = (digits.data / 16.0).astype("float32")     # (1797, 64): pixels scaled to 0..1
X_img = X_flat.reshape(-1, 8, 8)                    # (1797, 8, 8): the same pixels as images
y = digits.target
```

## 2. Compare vector models

```python
vector_models = {"mlp": "mlp", "resnet": "resnet", "kan": "kan"}
res = sc.benchmark(vector_models, X_flat, y, seeds=3, epochs=30)
```

```text output
SaturnCube benchmark: classification, 1797 rows, 3 seeds
split: random rows, NOT grouped (train 1078 / val 269 / test 450 rows). If rows share a source (patches of one image, repeated measurements) pass groups= or scores may be inflated; for time series use split='walk_forward'.
largest class = 10.2% of all rows

model                                       accuracy  balanced_accuracy            log_loss  vs best baseline  fit s   ok
-------------------------------------  -------------  -----------------  ------------------  ----------------  -----  ---
resnet                                 0.979 ± 0.003      0.978 ± 0.003    0.1103 ± 0.02072    +0.007 ± 0.005   1.50  3/3
mlp                                    0.976 ± 0.004      0.975 ± 0.004    0.1105 ± 0.01193  +0.004 ± 0.008 ~   0.42  3/3
kan                                    0.973 ± 0.003      0.973 ± 0.003  0.09571 ± 0.003832  +0.001 ± 0.006 ~   1.23  3/3
scaled logistic regression (baseline)  0.971 ± 0.008      0.971 ± 0.008    0.1093 ± 0.01924                 -   0.02  3/3
class prior (baseline)                 0.102 ± 0.000      0.100 ± 0.000           2.302 ± 0                 -   0.00  3/3

std is over seeds (each seed changes the split and the model initialisation)
~ = difference within noise (|mean| <= std of the paired difference)
result.reliability(model) gives the calibration table; log_loss, brier and ece need predict_proba
```

**How to read this table**

- Every model is trained and tested `seeds` times. Each seed changes the train/test split and the initial weights, so the
  `±` shows how much the result moves, not just one lucky run.
- The two **baseline** rows are added for you: a scaled logistic regression (needs scikit-learn) and a "class prior" model
  that ignores the input. A neural network that cannot beat the plain logistic regression has not earned its complexity.
- **vs best baseline** is the *paired* difference against the best baseline, over the same splits. A `~` after it means
  the difference is within noise: its size is no larger than its own spread across seeds. Do not read a `~` as a win.
- `ok 3/3` means all three runs finished. A model that fails shows `0/3` and the error, instead of stopping the comparison.
- The line about the split says the rows were split at random. If your rows share a source, such as several patches from
  one image, pass `groups=` (see [Tutorial 4](04-reproducible-experiments.md)).

## 3. Compare an image model

A convolutional network needs images, not flat rows, so it gets its own call on the same labels:

```python
cnn = sc.benchmark({"cnn": "cnn"}, X_img, y, seeds=3, epochs=30)
```

```text output
SaturnCube benchmark: classification, 1797 rows, 3 seeds
split: random rows, NOT grouped (train 1078 / val 269 / test 450 rows). If rows share a source (patches of one image, repeated measurements) pass groups= or scores may be inflated; for time series use split='walk_forward'.
largest class = 10.2% of all rows

model                                       accuracy  balanced_accuracy           log_loss  vs best baseline  fit s   ok
-------------------------------------  -------------  -----------------  -----------------  ----------------  -----  ---
cnn                                    0.990 ± 0.005      0.990 ± 0.005  0.02863 ± 0.01255    +0.019 ± 0.007   5.23  3/3
scaled logistic regression (baseline)  0.971 ± 0.008      0.971 ± 0.008   0.1093 ± 0.01924                 -   0.01  3/3
class prior (baseline)                 0.102 ± 0.000      0.100 ± 0.000          2.302 ± 0                 -   0.00  3/3

std is over seeds (each seed changes the split and the model initialisation)
result.reliability(model) gives the calibration table; log_loss, brier and ece need predict_proba
```

## What to take away

- In our run, `mlp` and `kan` are within noise of the logistic-regression baseline (the `~`). `resnet` is about 0.7
  percentage points ahead, a small gap that three seeds can only hint at. The convolutional network is about 1.9 points
  ahead, with a spread of 0.7 points, so it is the one clear gain here.
- Three seeds is a minimum. For a claim you want to keep, run more seeds and look at the paired differences.
- This dataset is tiny (8x8 images). Do not generalise these rankings to other data; run the comparison on yours.

## Next

[Tutorial 3](03-build-your-own-architecture.md) builds an architecture out of blocks.
