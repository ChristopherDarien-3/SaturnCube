"""Hugging Face Transformers integration (optional, ``pip install "saturncube[huggingface]"``).

    import saturncube as sc
    clf = sc.hf.from_pretrained("distilbert-base-uncased", task="sequence-classification")
    clf.fit(train_texts, train_labels, epochs=2)
    clf.predict(["a sentence"]); clf.evaluate(test_texts, test_labels)
    clf.module, clf.tokenizer, clf.config          # the original objects stay reachable

``transformers`` is imported only when something here is used, so ``import saturncube`` never needs it.
Training goes through transformers' own ``Trainer`` (which needs ``accelerate``); SaturnCube does not
reimplement the fine-tuning engine. Parameter-efficient fine-tuning wraps the model with a LoRA adapter
from ``peft`` (``apply_lora``, ``pip install "saturncube[peft]"``) instead of reimplementing PEFT either.
"""
from __future__ import annotations

import copy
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


def _peft():
    return optional_import("peft", "peft", "parameter-efficient fine-tuning (LoRA)")

# The peft task type for each of our tasks: it tells peft which modules to adapt and which output the
# wrapper model must return (a classification head, a causal LM output, ...).
_PEFT_TASKS = {"sequence-classification": "SEQ_CLS", "causal-lm": "CAUSAL_LM", "masked-lm": "MASKED_LM"}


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
    def n_trainable_params(self):
        """How many parameters the optimizer will update: with a LoRA adapter, only the adapter and the head."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    @property
    def peft_config(self):
        """The active PEFT configuration(s), or None when no adapter is applied. ``peft_config["default"]`` is the LoRA one."""
        return getattr(self.model, "peft_config", None)

    def _peft_model(self):
        """The PEFT adapter model wrapping the transformers model, or None. A plain model never imports peft."""
        if not self.peft_config:
            return None
        try:
            peft = _peft()
        except ImportError:  # adapters loaded by transformers itself, without peft installed
            return None
        return self.model if isinstance(self.model, peft.PeftModel) else None

    @property
    def classes_(self):
        labels = getattr(self.config, "id2label", None) or {}
        return np.array([labels.get(i, i) for i in range(getattr(self.config, "num_labels", 1))])

    def __repr__(self):
        extra = ", trainable=%d" % self.n_trainable_params if self.peft_config else ""
        return "HFModel(%s, task=%r, params=%d%s)" % (type(self.model).__name__, self.task, self.n_params, extra)

    # ------------------------------------------------------------------ data
    def _encode(self, texts, labels=None, max_length=256):
        import torch
        enc = self.tokenizer([str(t) for t in texts], padding=True, truncation=True, max_length=max_length,
                             return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.as_tensor(np.asarray(labels).astype(np.int64))
        return enc

    def _dataset(self, texts, labels, max_length=256):
        import torch
        enc = self._encode(texts, labels, max_length=max_length)

        class _Rows(torch.utils.data.Dataset):
            def __len__(self):
                return len(enc["input_ids"])

            def __getitem__(self, i):
                return {k: v[i] for k, v in enc.items()}
        return _Rows()

    # -------------------------------------------------------------- training
    def fit(self, texts, y, epochs=1, batch_size=8, lr=5e-5, val_data=None, seed=None, verbose=False, max_length=256):
        """Fine-tune a sequence-classification model with transformers' Trainer.

        y is one label per text: integer class ids, or the class names in ``classes_``.
        val_data=(texts, labels) adds a validation pass after every epoch, and max_length truncates every text
        for training and validation. Causal-LM and masked-LM fine-tuning is refused: it needs token-level
        labels and task-specific masking that are not implemented (use ``generate`` or the module's Trainer).
        """
        if self.task != "sequence-classification":
            raise ValueError("fit() fine-tunes sequence-classification models; this is %r. For causal-lm use generate() "
                             "or the model's own Trainer, and masked-lm fill-in is not covered yet." % self.task)
        tf = _transformers()
        import torch
        args = tf.TrainingArguments(
            output_dir=tempfile.mkdtemp(prefix="saturncube_hf_"),
            num_train_epochs=epochs, per_device_train_batch_size=batch_size, learning_rate=lr,
            seed=0 if seed is None else int(seed), report_to=[], save_strategy="no", logging_strategy="epoch",
            use_cpu=not torch.cuda.is_available(), disable_tqdm=not verbose, log_level="error")
        eval_ds = None
        if val_data is not None:
            eval_ds = self._dataset(val_data[0], self._label_indices(val_data[1]), max_length=max_length)
            args.eval_strategy = "epoch"
        trainer = tf.Trainer(model=self.model, args=args, eval_dataset=eval_ds,
                             train_dataset=self._dataset(texts, self._label_indices(y), max_length=max_length))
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
        """Labels as class indices: integer ids in range pass through, anything else is looked up in classes_.

        The lookup is an explicit {label: index} map: classes_ follows id2label's order, which is arbitrary,
        so a binary search over it would be wrong.
        """
        y, classes = np.asarray(y), self.classes_
        if y.dtype.kind in "biu" and len(classes) and y.min(initial=0) >= 0 and y.max(initial=-1) < len(classes):
            return y.astype(int)
        lookup = {label: i for i, label in enumerate(classes.tolist())}
        try:
            return np.array([lookup[v] for v in y.tolist()], dtype=int)
        except (KeyError, TypeError):
            raise ValueError("y contains labels that are not in the model's classes %s" % classes.tolist()) from None

    def evaluate(self, texts, y):
        if self.task != "sequence-classification":
            raise ValueError("evaluate needs labels; it is for sequence-classification models")
        idx, proba = self._label_indices(y), self.predict_proba(texts)
        hits = proba[np.arange(len(idx)), idx]
        return {"accuracy": float((proba.argmax(1) == idx).mean()), "loss": float(-np.mean(np.log(np.clip(hits, 1e-12, 1.0))))}

    # ------------------------------------------------ parameter-efficient fine-tuning
    def apply_lora(self, r=8, alpha=16, dropout=0.0, target_modules=None, **options):
        """Wrap the model with a LoRA adapter from peft, so ``fit`` updates only the adapter (and the head).

        r, alpha, dropout   the LoRA rank, scaling and dropout.
        target_modules      the module names to adapt; by default peft picks the standard ones for this
                            architecture (for BERT: query and value). For sequence classification peft
                            also trains the classifier head.
        options             passed to ``peft.LoraConfig`` (for example bias=, use_rslora=, modules_to_save=).
        Returns self. A second call raises; call merge_lora() first. Needs ``pip install "saturncube[peft]"``.
        """
        peft = _peft()
        if self._peft_model() is not None:
            raise ValueError("LoRA is already applied to this model: call merge_lora() before applying another adapter")
        options.setdefault("task_type", _PEFT_TASKS[self.task])
        config = peft.LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules, **options)
        self.model = peft.get_peft_model(self.model, config)
        return self

    def merge_lora(self):
        """Merge the adapter into the base weights and drop it: the model becomes a plain transformers model again.

        The merged weights give the same outputs as the adapter (up to float noise), and the result can be
        saved and used like any other model. Returns self.
        """
        peft_model = self._peft_model()
        if peft_model is None:
            raise ValueError("merge_lora needs an adapter: call apply_lora() first")
        self.model = peft_model.merge_and_unload()
        return self

    # -------------------------------------------------------------- persistence
    def save(self, path):
        """Write the model, the tokenizer and the task into a directory (Hugging Face files plus a small marker).

        A LoRA model is written as its adapter (an ``adapter`` subdirectory) plus the base weights it adapts,
        so load() restores the adapter exactly.
        """
        os.makedirs(path, exist_ok=True)
        marker, model = {"task": self.task}, self.model
        peft_model = self._peft_model()
        if peft_model is not None:
            peft_model.save_pretrained(os.path.join(path, "adapter"))
            model = copy.deepcopy(peft_model).unload()  # the adapter is saved: write the base weights without it
            marker["peft"] = {"adapter": "adapter"}
        model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        with open(os.path.join(path, _MARKER), "w", encoding="utf-8") as fh:
            json.dump(marker, fh)

    @classmethod
    def load(cls, path, task=None, trainable=False, **kwargs):
        """Reload a directory written by save() (offline: local_files_only is on).

        trainable=True keeps a saved LoRA adapter trainable; by default it is loaded for inference only.
        """
        marker = {}
        marker_path = os.path.join(str(path), _MARKER)
        if os.path.isfile(marker_path):
            marker = json.load(open(marker_path, encoding="utf-8"))
        if task is None:
            task = marker.get("task")
            if task is None:
                arch = " ".join(getattr(cls, "architectures", None) or getattr(getattr(cls, "config", None), "architectures", []) or [])
                task = ("causal-lm" if "CausalLM" in arch else "masked-lm" if "MaskedLM" in arch else "sequence-classification")
        model = from_pretrained(path, task=task, local_files_only=True, **kwargs)
        adapter = (marker.get("peft") or {}).get("adapter")
        if adapter:
            peft = _peft()
            model.model = peft.PeftModel.from_pretrained(model.model, os.path.join(str(path), adapter), is_trainable=trainable)
        return model
