# PEFT / LoRA

Optional integration: `pip install "saturncube[peft]"` (installs `peft`; it adapts the models of the Hugging Face integration, `saturncube[huggingface]`).

LoRA fine-tuning trains a small adapter instead of every weight, so a big pretrained model fits in little memory and the trained file is small. SaturnCube integrates with [Hugging Face PEFT](https://huggingface.co/docs/peft) rather than reimplementing it. `import saturncube` never imports `peft`, and a missing package raises an `ImportError` naming the extra.

```python
import saturncube as sc

clf = sc.hf.from_pretrained("distilbert-base-uncased")
clf.apply_lora(r=8, alpha=16)                 # peft picks the standard target modules; the head is trained too
print(clf.n_trainable_params, clf.n_params)   # the adapter is a small fraction of the model

clf.fit(train_texts, train_labels, epochs=2)
clf.save("saved/lora")                        # the adapter plus the base weights it adapts
again = sc.hf.HFModel.load("saved/lora", trainable=True)

clf.merge_lora()                             # fold the adapter into the weights: a plain model again
clf.save("saved/merged")
```

## API

- `HFModel.apply_lora(r=8, alpha=16, dropout=0.0, target_modules=None, **options)`: wraps the model in a LoRA adapter and returns self. `target_modules` defaults to peft's choice for the architecture (BERT: query and value); `options` go to `peft.LoraConfig` (`bias=`, `use_rslora=`, `modules_to_save=`, ...). For sequence classification peft also keeps the classifier head trainable. Applying a second adapter raises: `merge_lora()` first.
- `HFModel.peft_config`: the active PEFT configuration(s), or `None`. `peft_config["default"]` holds the LoRA settings (`r`, `lora_alpha`, `target_modules`, ...).
- `HFModel.n_trainable_params`: the parameters the optimizer updates; with an adapter, only the adapter and the head.
- `HFModel.merge_lora()`: merges the adapter into the base weights and drops it (the merged model gives the same outputs up to float noise), so the result saves and runs like any other model.
- `save(path)` / `HFModel.load(path, trainable=False)`: a LoRA model is saved as its adapter in `adapter/` plus the base weights in the root, and reloads exactly. The adapter loads for inference by default; `trainable=True` keeps it trainable.

The `fit` method is the same `Trainer` as for a plain model: the adapter is transparent to it.

## Verified and not verified

Verified on Windows, Python 3.14, transformers 5.23 and peft 0.22, with a tiny randomly initialised BERT classifier saved to a local directory (no download): applying LoRA leaves the base weights bit-identical after training while the adapter and head change; the adapter is under a quarter of the parameters; fine-tuning on a toy classification set reaches over 80% accuracy; a saved model reloads with identical probabilities (0 trainable parameters for inference, all of them again with `trainable=True`); merging reproduces the adapter's probabilities and returns a plain transformers model; and a missing package, a double apply and a merge without an adapter each give a clear error.

Not verified: other architectures and tasks (generation through a causal-LM adapter is untested), GPU, and loading a base model from the Hub. A model with an adapter is an `HFModel`; it is not a SaturnCube block and cannot be stacked in `sc.Architecture`.
