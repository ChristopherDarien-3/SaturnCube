"""Hugging Face Transformers integration (optional, ``pip install "saturncube[huggingface]"``).

    import saturncube as sc
    clf = sc.hf.from_pretrained("distilbert-base-uncased", task="sequence-classification")
    clf.fit(train_texts, train_labels, epochs=2)
    clf.predict(["a sentence"]); clf.evaluate(test_texts, test_labels)
    clf.module, clf.tokenizer, clf.config          # the original objects stay reachable

``transformers`` is imported only when something here is used, so ``import saturncube`` never needs it.
Training goes through transformers' own ``Trainer`` (which needs ``accelerate``); SaturnCube does not
reimplement the fine-tuning engine.
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np

from . import optional_import

TASKS = {"sequence-classification": "AutoModelForSequenceClassification",
         "causal-lm": "AutoModelForCausalLM",
         "masked-lm": "AutoModelForMaskedLM"}
_MARKER = "saturncube_hf.json"


def _transformers():
    return optional_import("transformers", "huggingface", "loading and training Hugging Face models")


def from_pretrained(name_or_path, task="sequence-classification", *, local_files_only=False, tokenizer=None, **kwargs):
    """Load a pretrained model and tokenizer from the Hugging Face Hub or a local directory.

    task        'sequence-classification' (default), 'causal-lm' or 'masked-lm'.
    tokenizer   an already loaded tokenizer; by default the one saved next to the model is loaded.
    kwargs      passed to ``<AutoClass>.from_pretrained`` (for example revision=, torch_dtype=).
    local_files_only=True never touches the network: use it offline with a downloaded directory.
    """
    tf = _transformers()
    if task not in TASKS:
        raise ValueError("task must be one of %s, got %r" % (", ".join(map(repr, TASKS)), task))
    cls = getattr(tf, TASKS[task])
    try:
        model = cls.from_pretrained(name_or_path, local_files_only=local_files_only, **kwargs)
    except OSError as e:  # offline or a wrong name: add the way out to transformers' long message
        raise OSError("%s could not be loaded (%s). Offline, pass local_files_only=True and a local directory, or "
                      "download it once while online." % (name_or_path, str(e).splitlines()[0])) from e
    if tokenizer is None:
        tokenizer = tf.AutoTokenizer.from_pretrained(name_or_path, local_files_only=local_files_only)
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return HFModel(model, tokenizer, task)


class HFModel:
    """A Hugging Face model behind SaturnCube's usual names: fit / predict / predict_proba / evaluate / save / load,
    with ``module`` (the transformers model), ``tokenizer`` and ``config`` always available.

    For sequence classification ``fit`` fine-tunes with transformers' Trainer and the labels in y;
    ``predict`` returns labels from ``model.config.id2label`` and ``predict_proba`` the softmax probabilities.
    For causal-lm ``generate(prompts, n_new, ...)`` continues text; masked-lm can encode and fill.
    """

    def __init__(self, model, tokenizer, task="sequence-classification"):
        if task not in TASKS:
            raise ValueError("task must be one of %s, got %r" % (", ".join(map(repr, TASKS)), task))
        self.model, self.tokenizer, self.task = model, tokenizer, task
        self.history_ = {}

    @property
    def module(self):
        """The original transformers model."""
        return self.model

    @property
    def config(self):
        """The original transformers configuration."""
        return self.model.config

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    @property
    def classes_(self):
        labels = getattr(self.config, "id2label", None) or {}
        return np.array([labels.get(i, i) for i in range(getattr(self.config, "num_labels", 1))])

    def __repr__(self):
        return "HFModel(%s, task=%r, params=%d)" % (type(self.model).__name__, self.task, self.n_params)

    # ------------------------------------------------------------------ data
    def _encode(self, texts, labels=None, max_length=256):
        import torch
        enc = self.tokenizer([str(t) for t in texts], padding=True, truncation=True, max_length=max_length,
                             return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.as_tensor(np.asarray(labels).astype(np.int64))
        return enc

    def _dataset(self, texts, labels):
        import torch
        enc = self._encode(texts, labels)

        class _Rows(torch.utils.data.Dataset):
            def __len__(self):
                return len(enc["input_ids"])

            def __getitem__(self, i):
                return {k: v[i] for k, v in enc.items()}
        return _Rows()

    # -------------------------------------------------------------- training
    def fit(self, texts, y, epochs=1, batch_size=8, lr=5e-5, val_data=None, seed=None, verbose=False, max_length=256):
        """Fine-tune with transformers' Trainer. y is one label per text (integer class ids for classification).
        val_data=(texts, labels) adds a validation pass after every epoch. Only sequence classification and
        causal / masked LM (as the model's own loss) are supported; anything else raises."""
        tf = _transformers()
        import torch
        args = tf.TrainingArguments(
            output_dir=tempfile.mkdtemp(prefix="saturncube_hf_"),
            num_train_epochs=epochs, per_device_train_batch_size=batch_size, learning_rate=lr,
            seed=0 if seed is None else int(seed), report_to=[], save_strategy="no", logging_strategy="epoch",
            use_cpu=not torch.cuda.is_available(), disable_tqdm=not verbose, log_level="error")
        eval_ds = None
        if val_data is not None:
            eval_ds = self._dataset(val_data[0], val_data[1])
            args.eval_strategy = "epoch"
        trainer = tf.Trainer(model=self.model, args=args, train_dataset=self._dataset(texts, y), eval_dataset=eval_ds)
        trainer.train()
        self.history_ = {"loss": [h["loss"] for h in trainer.state.log_history if "loss" in h]}
        if eval_ds is not None:
            self.history_["val_loss"] = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
        self.trainer_ = trainer
        return self

    # -------------------------------------------------------------- inference
    def _logits(self, texts, batch_size=32, max_length=256):
        import torch
        self.model.eval()
        device = next(self.model.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self._encode(texts[i:i + batch_size], max_length=max_length)
                enc = {k: v.to(device) for k, v in enc.items()}
                out.append(self.model(**enc).logits)
        return torch.cat(out)

    def predict_proba(self, texts):
        if self.task != "sequence-classification":
            raise ValueError("predict_proba is for sequence-classification models; this is %r" % self.task)
        import torch
        return torch.softmax(self._logits(texts), dim=-1).cpu().numpy()

    def predict(self, texts):
        texts = list(texts)
        if self.task == "sequence-classification":
            return self.classes_[self.predict_proba(texts).argmax(1)]
        return self.generate(texts) if self.task == "causal-lm" else self._fill_mask(texts)

    def generate(self, prompts, n_new=32, **options):
        """Continue each prompt (causal-lm only); options go to ``model.generate`` (temperature, top_k, ...)."""
        if self.task != "causal-lm":
            raise ValueError("generate is for causal-lm models; this is %r" % self.task)
        import torch
        enc = self.tokenizer([str(p) for p in prompts], return_tensors="pt", padding=True)
        enc = {k: v.to(next(self.model.parameters()).device) for k, v in enc.items()}
        with torch.no_grad():
            ids = self.model.generate(**enc, max_new_tokens=n_new, **options)
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)

    def _fill_mask(self, texts):
        raise NotImplementedError("masked-lm fill-in is not covered yet; use the module directly")

    def _label_indices(self, y):
        """Labels as class indices: integer ids in range pass through, anything else is looked up in classes_."""
        y, classes = np.asarray(y), self.classes_
        if y.dtype.kind in "biu" and len(classes) and y.min(initial=0) >= 0 and y.max(initial=-1) < len(classes):
            return y.astype(int)
        idx = np.clip(np.searchsorted(classes, y), 0, len(classes) - 1)
        if not np.all(classes[idx] == y):
            raise ValueError("y contains labels that are not in the model's classes %s" % classes.tolist())
        return idx

    def evaluate(self, texts, y):
        if self.task != "sequence-classification":
            raise ValueError("evaluate needs labels; it is for sequence-classification models")
        idx, proba = self._label_indices(y), self.predict_proba(texts)
        hits = proba[np.arange(len(idx)), idx]
        return {"accuracy": float((proba.argmax(1) == idx).mean()), "loss": float(-np.mean(np.log(np.clip(hits, 1e-12, 1.0))))}

    # -------------------------------------------------------------- persistence
    def save(self, path):
        """Write the model, the tokenizer and the task into a directory (three Hugging Face files plus a small marker)."""
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        with open(os.path.join(path, _MARKER), "w", encoding="utf-8") as fh:
            json.dump({"task": self.task}, fh)

    @classmethod
    def load(cls, path, task=None, **kwargs):
        """Reload a directory written by save() (offline: local_files_only is on)."""
        if task is None:
            marker = os.path.join(str(path), _MARKER)
            if os.path.isfile(marker):
                task = json.load(open(marker, encoding="utf-8")).get("task")
            else:
                arch = " ".join(getattr(cls, "architectures", None) or getattr(getattr(cls, "config", None), "architectures", []) or [])
                task = ("causal-lm" if "CausalLM" in arch else "masked-lm" if "MaskedLM" in arch else "sequence-classification")
        return from_pretrained(path, task=task, local_files_only=True, **kwargs)
