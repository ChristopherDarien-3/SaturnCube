# Tutorial 1: Your first neural network

**Time:** about 5 seconds on a laptop CPU. **You need:** SaturnCube installed (see [Install](../INSTALL.md)).

You will train a small neural network, check how well it does, make predictions, save it, load it back, and look inside it.
Every code block on this page is run by the project's test suite, and the output blocks are copied from a real run.

## 1. Make some data

SaturnCube models take plain NumPy arrays: `X` with one row per example, `y` with one label per row. Here the label is 1
when the first two features add up to more than zero.

```python
import numpy as np
import saturncube as sc

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 8)).astype("float32")
y = (X[:, 0] + X[:, 1] > 0).astype("int64")

X_train, X_test = X[:400], X[400:]
y_train, y_test = y[:400], y[400:]
```

## 2. Train

```python
model = sc.MLP(hidden=(32, 16), seed=42)
model.fit(X_train, y_train)
```

`hidden=(32, 16)` is two hidden layers. `seed=42` makes the run repeatable. Because `y` holds whole numbers, SaturnCube
treats this as classification; floating-point labels would make it a regression. By default the inputs are standardised
using the training data's mean and spread (`normalize=True`) and training runs for 60 epochs (`epochs=60`).

## 3. Evaluate and predict

```python
print(model.evaluate(X_test, y_test))
```

```text output
{'loss': 0.09338706731796265, 'accuracy': 0.9800000190734863}
```

`evaluate` returns a dictionary: `loss` and `accuracy` for classification. Predicting works the same way for every
SaturnCube model:

```python
print(model.predict(X_test[:5]), y_test[:5])
print(model.predict_proba(X_test[:2]).round(3))
```

```text output
[1 1 1 0 0] [1 1 0 0 0]
[[0.003 0.997]
 [0.001 0.999]]
```

`predict` gives class labels (the first array) and `predict_proba` gives one probability per class for each row.
The second array in the first line holds the true labels, so you can compare the two by eye.

## 4. Save and load

```python
model.save("my_first_model.pt")
loaded = sc.MLP.load("my_first_model.pt")
print(np.array_equal(model.predict(X_test), loaded.predict(X_test)))
```

```text output
True
```

> **Only load files you trust.** `load` uses PyTorch's pickle-based loading, which can run code from a malicious file.
> Load only files you created yourself or that come from a source you trust.

## 5. Look inside: it is plain PyTorch

```python
print(model)
print(model.module)
print(model.n_params)
```

```text output
MLP(task=classification, input_dim=8, output_dim=2, params=850)
MLPNet(
  (0): Linear(in_features=8, out_features=32, bias=True)
  (1): ReLU()
  (2): Linear(in_features=32, out_features=16, bias=True)
  (3): ReLU()
  (4): Linear(in_features=16, out_features=2, bias=True)
)
850
```

`model.module` is an ordinary `torch.nn.Module`. You can inspect it, copy its weights, or train it with your own loop.
SaturnCube never hides the PyTorch object.

## Next

[Tutorial 2](02-comparing-architectures.md) trains several architectures on the same data and compares them fairly.
