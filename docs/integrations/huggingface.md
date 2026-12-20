# Hugging Face Transformers

Optional integration: `pip install "saturncube[huggingface]"` (installs `transformers` and `accelerate`, which its `Trainer` needs).

SaturnCube integrates with Transformers without depending on it. `import saturncube` never imports it; a missing package raises an `ImportError` that names the extra to install. The original objects stay reachable: `model.module` is the transformers model, and `model.tokenizer` / `model.config` are the originals.

Parameter-efficient fine-tuning with LoRA is on its own page: [PEFT / LoRA](peft.md).

```python
import saturncube as sc

clf = sc.hf.from_pretrained("distilbert-base-uncased", task="sequence-classification")
clf.fit(train_texts, train_labels, epochs=2, val_data=(val_texts, val_labels))
clf.predict(["a sentence"]); clf.predict_proba(["a sentence"])
clf.evaluate(test_texts, test_labels)
clf.save("saved/distilbert"); again = sc.hf.HFModel.load("saved/distilbert")
```

## API

`sc.hf.from_pretrained(name_or_path, task="sequence-classification", *, local_files_only=False, tokenizer=None, **kwargs)`

- Loads from the Hugging Face Hub or a local directory; `local_files_only=True` never touches the network.
- `task`: `"sequence-classification"` (default), `"causal-lm"` or `"masked-lm"`.
- `kwargs` go to the `AutoModel...from_pretrained` call.

`HFModel` has `fit(texts, y, epochs=1, batch_size=8, lr=5e-5, val_data=None, seed=None, verbose=False, max_length=256)` (fine-tuning a sequence-classification model through transformers' own `Trainer`, not a second training engine; `y` may be class ids or the names in `classes_`, and `max_length` applies to training and validation; causal-LM and masked-LM fine-tuning is refused until its token-level data preparation exists, so use `generate` for causal LMs), `predict`, `predict_proba`, `evaluate`, `generate(prompts, n_new, **options)` for causal LMs, `save(path)` / `HFModel.load(path)`, plus `module`, `tokenizer`, `config`, `classes_`, `n_params` and `history_` (training and validation loss per epoch).

## Verified and not verified

Verified on Windows, Python 3.14, transformers 5.23 and accelerate 1.16, with a tiny randomly initialised BERT saved to a local directory (no download): loading from a directory, tokenizer use, fine-tuning to over 80% on a toy classification set, save and reload with identical probabilities, and the clear dependency error. Loading from the Hub uses the same code path and has an opt-in test (`SATURNCUBE_HF_HUB_TEST=1`).

Not verified: Python 3.9 to 3.11, GPU, and real pretrained checkpoints. Not covered: masked-LM fill-in, and a `HFModel` cannot be used as a block inside `sc.Architecture` (that builder composes SaturnCube sequence blocks only).
