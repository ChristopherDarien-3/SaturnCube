# Usage

Every model supports the same methods:

| Method | What it does |
|---|---|
| `fit(X, y, epochs=None, val_data=None)` | Train. Calling it again continues training. |
| `predict(X)` | Class labels (classification) or values (regression). |
| `predict_proba(X)` | Class probabilities (classification only). |
| `evaluate(X, y)` | Accuracy and loss, or MSE, RMSE and R². |
| `save(path)` / `Model.load(path)` | Persist and restore weights, preprocessing and settings. |
| `.module` | The raw `torch.nn.Module`, for full control. |

Defaults that do the repetitive work:

- **Task detection:** integer, bool or string labels mean classification; float targets mean regression. Override with `task="classification"` or `task="regression"`.
- **Dimensions:** `input_dim` and `output_dim` are inferred from the data (you may pass them explicitly).
- **Preprocessing:** inputs are standardized using training statistics (`normalize=False` to disable) and the same transform is applied at prediction time.
- **Training:** Adam, mini-batches, optional validation data and early stopping.

```python
model = sc.ResNet(width=128, depth=4, lr=1e-3, epochs=100, patience=10, seed=0)
model.fit(X_train, y_train, val_data=(X_val, y_val))
model.save("resnet.pt")

model = sc.ResNet.load("resnet.pt")
model.module            # plain torch.nn.Module
```

Shared training options (all models): `lr`, `epochs`, `batch_size`, `weight_decay`, `normalize`, `patience`, `device`, `seed`, `verbose`, `val_split`.

`patience` is early stopping: training stops when the validation loss has not improved for that many epochs, and the best
weights are restored. The default, `patience="auto"`, means **10 for regression and off for classification**; `patience=None`
turns it off and an integer sets it yourself. If you do not pass `val_data=`, the model holds out `val_split` (default 0.1,
stratified for classification) of the training rows for this. The automatic default only applies when that holdout has at least
20 rows (about 200 training rows); below that a validation loss is mostly noise and early stopping stays off, silently. An
explicit `patience=k` always applies, and with `val_split=0` it warns that it has nothing to monitor. After `fit`, `n_val_`,
`best_epoch_` and `stopped_epoch_` say what happened. `partial_fit` never holds rows out.

Why regression only: on small noisy regression sets the models overfit badly without it (`diabetes` r²: `mlp` 0.16 -> 0.42,
`highway` -0.14 -> 0.39), while on noisy classification early stopping cost 0.04 to 0.05 accuracy. It is not free on
regression either: it takes 10% of the rows away from training and gave small losses on some smoother sets (up to -0.065 for
`rbf`). Numbers and caveats are in [docs/TUNING.md](https://github.com/ChristopherDarien-3/SaturnCube/blob/HEAD/docs/TUNING.md). Fits that used to train for the full `epochs` on
regression data now may stop early; pass `patience=None` to get the old behaviour. No default learning rate or epoch count was
changed.

The first fit in a process is slow (about a second here, 10-20 s on a cold disk) because PyTorch imports its optimizer machinery
lazily. Call `sc.warmup()` once before timing anything; `sc.benchmark` does it for you.
