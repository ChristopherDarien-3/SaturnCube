"""A composable training loop for research code: you write the step, Trainer runs the loop."""
from __future__ import annotations

import math
import statistics

import torch

from .base import LOSS_JUMP_FACTOR, TrainingDivergedError, TrainingReport
from .optim import make_optimizer


class EMA:
    """Exponential moving average of one module's parameters and buffers into another."""

    def __init__(self, source, target, decay=0.999):
        self.source, self.target, self.decay = source, target, decay
        for kind, a, b in (("parameter", list(source.parameters()), list(target.parameters())),
                          ("buffer", list(source.buffers()), list(target.buffers()))):
            if len(a) != len(b):
                raise ValueError("EMA needs the same %ss in source and target, got %d and %d" % (kind, len(a), len(b)))

    def update(self, decay=None):
        """One EMA step: parameters and floating buffers move toward the source; other buffers are copied."""
        d = self.decay if decay is None else float(decay)
        with torch.no_grad():
            for s, t in zip(self.source.parameters(), self.target.parameters()):
                self._blend(s, t, d)
            for s, t in zip(self.source.buffers(), self.target.buffers()):
                self._blend(s, t, d)

    @staticmethod
    def _blend(s, t, d):
        if t.is_floating_point():
            t.mul_(d).add_(s.detach().to(t), alpha=1 - d)
        else:
            t.copy_(s)


class Trainer:
    """A small training loop for research code: you write the step, it runs the loop.

    track_gradients=None (the default) records the gradient norm only when clip_grad_norm is set; True always
    records it (one extra pass over the gradients per step), False never.
    """

    def __init__(self, model, optimizer="adamw", lr=1e-3, weight_decay=0.0, scheduler=None,
                 clip_grad_norm=None, accumulate=1, ema=None, callbacks=None, device=None, seed=None,
                 track_gradients=None):
        if isinstance(accumulate, bool) or not isinstance(accumulate, int) or accumulate < 1:
            raise ValueError("accumulate must be a positive integer, got %r" % (accumulate,))
        if clip_grad_norm is not None and (isinstance(clip_grad_norm, bool)
                                          or not isinstance(clip_grad_norm, (int, float)) or clip_grad_norm <= 0):
            raise ValueError("clip_grad_norm must be None (off) or a positive number, got %r" % (clip_grad_norm,))
        self.model = model
        if isinstance(optimizer, torch.optim.Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = make_optimizer(optimizer, model.parameters(), lr, weight_decay, module=model)
        self.scheduler, self.ema = scheduler, ema
        self.clip_grad_norm = None if clip_grad_norm is None else float(clip_grad_norm)
        self.track_gradients = (self.clip_grad_norm is not None) if track_gradients is None else bool(track_gradients)
        self.accumulate = accumulate
        self.callbacks = list(callbacks or [])
        self.device = None if device is None else torch.device(device)
        self.seed = seed
        self.history_ = {}
        self._reset_run()

    def _reset_run(self):
        self._diverged, self._last_finite = None, float("nan")
        self._norms, self._epoch_norms, self._grad_epoch_means = [], [], []

    def fit(self, batches, step, epochs=1, val_batches=None, val_step=None, verbose=False):
        """Train for `epochs` passes over `batches`. step(batch) returns {"loss": tensor, ...extras}.
        val_step defaults to step. `batches` and `val_batches` are re-iterated every epoch (a list or a DataLoader),
        or are a function returning a fresh iterable, for streaming data. A one-shot generator is refused when
        epochs > 1. Returns self."""
        for name, source in (("batches", batches), ("val_batches", val_batches)):
            if epochs > 1 and hasattr(source, "__next__"):
                raise ValueError("%s is a one-shot iterator, which is empty after the first epoch. Pass a list, a "
                                 "DataLoader, or a function that returns a new iterator (e.g. lambda: make_batches())"
                                 % name)
        if self.device is not None:
            self.model.to(self.device)
        if self.seed is not None:
            torch.manual_seed(self.seed)
        self.history_ = {}
        self._reset_run()
        model = self.model
        for cb in self.callbacks:
            cb.on_train_begin(model)
        try:
            for ep in range(epochs):
                model.train()
                losses, extras, micro = [], {}, 0
                for batch in self._epoch_batches(batches):
                    out = step(self._to_device(batch))
                    if not isinstance(out, dict) or "loss" not in out:
                        raise ValueError("step(batch) must return a dict with a 'loss' entry")
                    loss = out["loss"]
                    value = loss.detach().item()
                    if not math.isfinite(value):
                        kind = "NaN" if math.isnan(value) else "infinite"
                        self._diverged = {"epoch": ep, "step": micro, "loss": kind,
                                          "last_finite_loss": self._last_finite}
                        self._finish_epoch_norms()
                        raise TrainingDivergedError(self._diverged_message())
                    if not loss.requires_grad:
                        raise ValueError("step(batch) returned a loss that does not require grad; "
                                         "the Trainer backpropagates it")
                    if micro % self.accumulate == 0:
                        self.optimizer.zero_grad()
                    (loss / self.accumulate).backward()
                    micro += 1
                    if micro % self.accumulate == 0:
                        self._optimizer_step()
                    self._last_finite = value
                    losses.append(value)
                    for name, v in out.items():
                        v = self._as_number(v)
                        if name != "loss" and v is not None:
                            extras.setdefault(name, []).append(v)
                if micro % self.accumulate:
                    self._optimizer_step()
                self._finish_epoch_norms()
                if not losses:
                    continue
                logs = {"loss": sum(losses) / len(losses)}
                for name, vs in extras.items():
                    logs[name] = sum(vs) / len(vs)
                if val_batches is not None:
                    logs.update(self._validate(val_batches, val_step or step))
                if self.scheduler is not None:
                    self.scheduler.step()
                for name, v in logs.items():
                    self.history_.setdefault(name, []).append(v)
                for cb in self.callbacks:
                    cb.on_epoch_end(model, ep, logs)
                if verbose:
                    msg = "epoch %d/%d loss=%.4f" % (ep + 1, epochs, logs["loss"])
                    if "val_loss" in logs:
                        msg += " val_loss=%.4f" % logs["val_loss"]
                    print(msg)
        finally:
            for cb in self.callbacks:
                cb.on_train_end(model)
        return self

    def _optimizer_step(self):
        if self.clip_grad_norm is not None or self.track_gradients:  # the norm pass is not free: skip it when unused
            limit = self.clip_grad_norm if self.clip_grad_norm is not None else float("inf")
            norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), limit))
            self._norms.append(norm)
            self._epoch_norms.append(norm)
        self.optimizer.step()
        if self.ema is not None:
            self.ema.update()

    def _finish_epoch_norms(self):
        if self._epoch_norms:
            self._grad_epoch_means.append(sum(self._epoch_norms) / len(self._epoch_norms))
            self._epoch_norms = []

    @staticmethod
    def _epoch_batches(source):
        """The batches for one pass: `source` itself if iterable, otherwise what calling it returns."""
        return source() if callable(source) and not hasattr(source, "__iter__") else source

    def _validate(self, batches, step):
        self.model.eval()
        totals = {}
        try:
            with torch.no_grad():
                for batch in self._epoch_batches(batches):
                    for name, v in step(self._to_device(batch)).items():
                        v = self._as_number(v)
                        if v is not None:
                            totals.setdefault(name, []).append(v)
        finally:
            self.model.train()
        return {"val_" + name: sum(vs) / len(vs) for name, vs in totals.items()}

    def _to_device(self, x):
        if self.device is None:
            return x
        if torch.is_tensor(x):
            return x.to(self.device)
        if isinstance(x, dict):
            return {k: self._to_device(v) for k, v in x.items()}
        if isinstance(x, tuple) and hasattr(x, "_fields"):  # namedtuple
            return type(x)(*(self._to_device(v) for v in x))
        if isinstance(x, (list, tuple)):
            return type(x)(self._to_device(v) for v in x)
        return x

    @staticmethod
    def _as_number(v):
        if torch.is_tensor(v):
            return float(v.detach()) if v.numel() == 1 else None
        if isinstance(v, (int, float)):
            return float(v)
        return None

    def _diverged_message(self):
        x = self._diverged
        return ("training diverged: the loss became %s at epoch %d, step %d (the last finite batch loss was %.4g). "
                "Things to try: a smaller learning rate (for example lr=1e-4), gradient clipping "
                "(clip_grad_norm=1.0), checking the inputs for extreme values, and for a stacked architecture "
                "fewer or shallower blocks. training_report() shows the gradient norms recorded before this point."
                % (x["loss"], x["epoch"] + 1, x["step"] + 1, x["last_finite_loss"]))

    def _grad_norm_summary(self):
        if not self._norms:
            return None
        finite = [x for x in self._norms if math.isfinite(x)]
        return {"typical": float(statistics.median(finite)) if finite else float("nan"),
                "max": max(finite) if finite else float("nan"),
                "last_epoch_mean": self._grad_epoch_means[-1] if self._grad_epoch_means else float("nan"),
                "steps": len(self._norms),
                "clipped_steps": sum(1 for x in self._norms
                                     if self.clip_grad_norm is not None and x > self.clip_grad_norm),
                "per_epoch_mean": list(self._grad_epoch_means)}

    def training_report(self):
        """A TrainingReport for the last fit: losses, gradient norms, clipping, divergence and observations."""
        loss = list(self.history_.get("loss", []))
        val = list(self.history_.get("val_loss", []))
        if not loss and self._diverged is None:
            return TrainingReport({"status": "not trained"})
        obs = []
        for i in range(1, len(loss)):
            best_before = min(loss[:i])
            if (math.isfinite(loss[i]) and best_before > 0 and loss[i] > LOSS_JUMP_FACTOR * best_before
                    and loss[i] > 1e-3):
                obs.append("the training loss rose from %.4g to %.4g at epoch %d "
                           "(flagged above %g times the best earlier epoch)"
                           % (best_before, loss[i], i + 1, LOSS_JUMP_FACTOR))
                break
        return TrainingReport({"status": "diverged (loss became NaN or infinite)" if self._diverged else "ok",
                               "epochs_run": len(loss), "best_epoch": None,
                               "loss_first": loss[0] if loss else None, "loss_last": loss[-1] if loss else None,
                               "loss_min": min(loss) if loss else None,
                               "val_loss_last": val[-1] if val else None, "val_loss_min": min(val) if val else None,
                               "grad_norm": self._grad_norm_summary(), "clip_grad_norm": self.clip_grad_norm,
                               "diverged": self._diverged, "observations": obs})
