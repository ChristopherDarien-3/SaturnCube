# Preparing your own data (v0.7)

Real datasets are messy. SaturnCube can load a CSV (or a DataFrame, dict, list of dicts or array), work out what each
column is, clean it, split it and hand back arrays in the shape your model expects. Nothing happens silently:
`report()` lists every decision and each one can be overridden.

```python
import saturncube as sc

data = sc.load_dataset("customers.csv", target="Purchased")
print(data.report())                 # detected column types, what will be done, and warnings

prepared = data.prepare(test_size=0.2, val_size=0.1, seed=0)
model = sc.MLP(hidden=(64, 32)).fit(prepared.X_train, prepared.y_train)
print(model.evaluate(prepared.X_test, prepared.y_test))
labels = prepared.decode_target(model.predict(prepared.X_test))        # back to the original labels

prepared.save("pipeline.json")       # later: sc.load_pipeline("pipeline.json").transform(new_rows)
```

What it handles by default:

| Problem | Behaviour |
|---|---|
| Delimiter, header, ragged rows | `;` `,` tab and `\|` are detected; short or long rows are padded or truncated and reported |
| Number-like text | `"$52,000"`, `"12%"`, `"(5)"`, `"1e3"` become numbers; stray text in a numeric column counts as missing |
| Missing values | `""`, `N/A`, `?`, `null`, `-`, ... are missing. Numbers: median (or mean/zero) plus an optional missing-flag column. Categories: their own category |
| Categories | Case and whitespace variants are merged; one-hot of the 20 most common values; unseen values at inference map to "other" |
| Booleans and dates | `yes/no/y/n/true/false` become 0/1; dates become year, month, day, weekday and timestamp |
| Identifier, free-text, constant and mostly-empty columns | Dropped, and the report says why (`keep=[...]` overrides) |
| Target | Task is inferred (override with `task=`); rows without a target are removed; labels are encoded and `decode_target` restores them |
| Leakage | All statistics are fitted on the training rows only; a stratified split keeps class balance; suspiciously perfect features are flagged |

Other model types:

```python
seq = data.prepare_sequences(window=24, horizon=1, target="demand", time_column="date")   # (n, 24, features), chronological split
img = data.prepare_images(target="label")                    # flat pixel columns (e.g. MNIST CSV) -> (n, 1, 28, 28)

result = sc.auto_model("customers.csv", target="Purchased", model="random_forest")        # load, clean, split, train, evaluate
result.metrics; result.predict(new_rows)
```

`auto_model` picks the preparation from the model's family (tabular for vector and classical models; `window=` for sequence
models; pixel columns for the CNN) and explains what to do for models it cannot prepare for automatically (graphs, pairs, ...).
Models also give a clear error if you pass text or NaN values directly. The detection is heuristic, so read the report:
a numeric code such as a zip code can be forced to categorical with `categorical=["zip"]`. Free-text columns are dropped here;
for documents use `sc.TextModel` (next sections). Graphs and multi-table data are not handled yet. Install pandas (`pip install saturncube[data]`) to pass DataFrames.
