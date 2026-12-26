"""Shared base class, trainer and registry for saturncube models."""
from __future__ import annotations

import time
import warnings

import math

import platform
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .optim import make_optimizer

REGISTRY: dict = {}
_WARMED = False
AUTO_MIN_VAL_ROWS = 20  # patience='auto' needs at least this many held-out rows, else it stays off


def warmup():
    """Pay PyTorch's one-time start-up cost now. Returns the seconds spent (0.0 if already warm).

    The first torch.optim optimizer built in a process makes PyTorch import ~900 modules lazily: about a second on
    a warm machine and 10-20 s on a cold disk (Colab, first run after install). It is PyTorch's cost, not a
    property of any model, but it lands on whichever model is fitted first, so call this before timing anything.
    """
    global _WARMED
    if _WARMED:
        return 0.0
    t0 = time.perf_counter()
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(m.parameters())
    m(torch.zeros(2, 2)).sum().backward()
    opt.step()
    _WARMED = True
    return time.perf_counter() - t0


def register(name, family="vector", hidden=False):
    """Register a class under `name`. hidden=True keeps it creatable by name but out of available()."""
    def deco(cls):
        cls.name, cls.family, cls.hidden = name, family, hidden
        REGISTRY[name] = cls
        return cls
    return deco


class TrainingDivergedError(RuntimeError):
    """Raised when the training loss becomes NaN or infinite. `model.training_report()` still describes the run up to that point."""


# observations in a training report are descriptive and use these explicit thresholds
LOSS_JUMP_FACTOR = 10.0       # an epoch whose loss is more than this many times the best earlier epoch
GRAD_SPIKE_RATIO = 100.0      # the largest gradient norm is more than this many times the typical (median epoch-mean) norm


class TrainingCallback:
    """Hooks the trainer calls: on_train_begin(model), on_epoch_end(model, epoch, logs), on_train_end(model).
    Pass instances to fit(callbacks=[...]) (and fit_lm). logs holds {'loss', 'val_loss'} for fit and
    {'loss', 'lr', 'grad_norm'} for fit_lm. Callbacks run for models trained by the standard trainer;
    a subclass with its own training loop only calls them if it goes through BaseModel._fit."""

    def on_train_begin(self, model):
        pass

    def on_epoch_end(self, model, epoch, logs):
        pass

    def on_train_end(self, model):
        pass


class TrainingReport:
    """What was recorded while a model trained: losses, gradient norms, clipping, and whether it diverged.
    Print it, or use `.to_dict()`. The observations are descriptions with stated thresholds, not verdicts about the cause."""

    def __init__(self, data):
        self.data = data
        self.status = data["status"]

    def to_dict(self):
        return dict(self.data)

    def __getitem__(self, key):
        return self.data[key]

    def __str__(self):
        d = self.data
        lines = ["Training report", "---------------", "Status:           %s" % d["status"]]
        if d["status"] == "not trained":
            return "\n".join(lines + ["(this model has not been fitted in this session)"])
        lines.append("Epochs run:       %d%s" % (d["epochs_run"], " (stopped early; best epoch %d)" % (d["best_epoch"] + 1) if d.get("best_epoch") is not None else ""))
        if d["loss_first"] is not None:
            lines.append("Training loss:    first %.4g, last %.4g, lowest %.4g" % (d["loss_first"], d["loss_last"], d["loss_min"]))
        if d.get("val_loss_last") is not None:
            lines.append("Validation loss:  last %.4g, lowest %.4g" % (d["val_loss_last"], d["val_loss_min"]))
        g = d["grad_norm"]
        if g is None:
            lines.append("Gradient norm:    not recorded (track_gradients=False, or this model does not train by ordinary backpropagation)")
        else:
            lines.append("Gradient norm:    typical %.4g, largest %.4g, last epoch %.4g (%d steps)" % (g["typical"], g["max"], g["last_epoch_mean"], g["steps"]))
            if d["clip_grad_norm"] is not None:
                lines.append("Clipping:         at norm %.4g; %d of %d steps were clipped" % (d["clip_grad_norm"], g["clipped_steps"], g["steps"]))
        if d["diverged"]:
            x = d["diverged"]
            lines.append("Diverged:         loss was %s at epoch %d, step %d (last finite batch loss %.4g)" % (x["loss"], x["epoch"] + 1, x["step"] + 1, x["last_finite_loss"]))
        for note in d["observations"]:
            lines.append("Observation:      " + note)
        return "\n".join(lines)

    __repr__ = __str__


def unknown_model_error(name):
    """The one ValueError every entry point raises for a name that is not registered (with close matches)."""
    import difflib
    close = difflib.get_close_matches(str(name).lower(), available(include_hidden=True), n=3)
    hint = " (did you mean %s?)" % ", ".join(map(repr, close)) if close else ""
    return ValueError("unknown model %r%s; sc.available() lists the %d registered names" % (name, hint, len(available())))


def resolve_model(model):
    """A registry name or a class -> the class. Wrappers (Calibrated, SeedEnsemble, ...) use this to accept both."""
    if isinstance(model, str):
        key = model.lower()
        if key not in REGISTRY:
            raise unknown_model_error(model)
        return REGISTRY[key]
    if isinstance(model, type):
        return model
    raise TypeError("model must be a registry name or a class, not %s (an instance cannot be rebuilt per fit)"
                    % type(model).__name__)


# Support tiers: what a user can expect from an entry. Core is documented, tested and supported; research
# entries are experiments whose results need tuning; extensions are standalone toolboxes around the models.
TIERS = ("core", "research", "extensions")
_FAMILY_TIER = {"agent": "research", "bandit": "research", "bio": "research",
                "search": "extensions", "symbolic": "extensions", "cognition": "extensions", "codegen": "extensions",
                "experiment": "extensions", "verification": "extensions"}
_RESEARCH_NAMES = {"fa", "dfa", "forward_gradient", "local_error", "synthetic_gradients", "equilibrium_propagation",
                   "contrastive_hebbian", "predictive_coding"}  # experimental learning rules


def tier_of(model):
    """The support tier of a registry name or class: 'core' (documented, tested, supported), 'research'
    (experimental models and learning methods whose results need tuning) or 'extensions' (standalone tools)."""
    cls = resolve_model(model)
    if getattr(cls, "tier", None):
        return cls.tier
    if getattr(cls, "name", None) in _RESEARCH_NAMES:
        return "research"
    return _FAMILY_TIER.get(getattr(cls, "family", None), "core")


def available(family=None, include_hidden=False, tier=None):
    """Names of registered entries, optionally filtered by family or support tier (see tier_of). Hidden
    helpers (for example the `unit_tests` runner, which is not a model) are left out unless include_hidden=True."""
    if tier is not None and tier not in TIERS:
        raise ValueError("tier must be one of %s, got %r" % (", ".join(map(repr, TIERS)), tier))
    return sorted(n for n, c in REGISTRY.items()
                  if family in (None, c.family) and (include_hidden or not getattr(c, "hidden", False))
                  and (tier is None or tier_of(c) == tier))


# Names other libraries use, mapped to the name(s) SaturnCube uses; only ever a suggestion, never applied silently.
OPTION_ALIASES = {"d_state": ["state_dim"], "state_size": ["state_dim"], "state_dimension": ["state_dim"], "num_layers": ["n_layers", "layers"],
                  "n_layer": ["n_layers", "layers"], "layer": ["layers", "n_layers"], "depth": ["n_layers", "layers"], "num_heads": ["n_heads"],
                  "n_head": ["n_heads"], "heads": ["n_heads"], "kernel": ["kernel_size"], "kernel_width": ["kernel_size"],
                  "dropout_rate": ["dropout"], "drop": ["dropout"], "num_latents": ["n_latents"], "latents": ["n_latents"],
                  "num_memory": ["n_memory"], "window_size": ["window"], "learning_rate": ["lr"], "n_epochs": ["epochs"], "num_epochs": ["epochs"],
                  "random_state": ["seed"], "bs": ["batch_size"]}
HIDDEN_ALIASES = {"d_model", "hidden_size", "hidden_dim", "dim", "width", "d_hidden", "embed_dim"}


def option_hint(key, valid):
    """' Did you mean ...?' text for an unknown option `key`, given the valid names (may be empty)."""
    import difflib
    if key in HIDDEN_ALIASES and "hidden" in valid:
        return " Did you mean 'hidden'?"
    close = [a for a in OPTION_ALIASES.get(key, []) if a in valid]          # a known name from another library wins
    if not close:
        close = difflib.get_close_matches(key, list(valid), n=2, cutoff=0.6)
    return " Did you mean %s?" % " or ".join(map(repr, close)) if close else ""


def model_options(cls, training=False):
    """{name: default} of the options a registered model accepts, read from the __init__ signatures along its class
    hierarchy. training=False leaves out the options every model shares (lr, epochs, seed, ...)."""
    import inspect
    options = {}
    for klass in cls.__mro__:
        if klass is object or (klass is BaseModel and not training):
            break
        if "__init__" in klass.__dict__:
            for name, p in inspect.signature(klass.__init__).parameters.items():
                if name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
                    options.setdefault(name, None if p.default is p.empty else p.default)
    return options


def unexpected_keyword_error(cls, error):
    """If `error` is Python's complaint about an unexpected keyword argument, return a ValueError that names the model,
    suggests the intended option and lists what is valid; otherwise None."""
    import re
    found = re.search(r"unexpected keyword argument '(\w+)'", str(error))
    if not found:
        return None
    key, name = found.group(1), getattr(cls, "name", None) or cls.__name__
    own, shared = model_options(cls), model_options(cls, training=True)
    shared = [k for k in shared if k not in own]
    return ValueError("%s: unknown option %r.%s Options of this model: %s. Options every model accepts: %s."
                      % (name, key, option_hint(key, list(own) + shared), ", ".join(own) or "none", ", ".join(shared)))


def construct(cls, *args, **kwargs):
    """cls(*args, **kwargs), with a clear error naming the valid options when an option name is wrong."""
    try:
        return cls(*args, **kwargs)
    except TypeError as e:
        better = unexpected_keyword_error(cls, e)
        if better is None:
            raise
        raise better from e


def create(name, *args, **kwargs):
    """Build a model by registry name: create("kan", hidden=(16,))."""
    key = name.lower()
    if key not in REGISTRY:
        raise unknown_model_error(name)
    return construct(REGISTRY[key], *args, **kwargs)


def to_float_array(X):
    """Convert input features to a finite float32 array, or raise an error that says how to fix the data."""
    try:
        X = np.asarray(X, dtype=np.float32)
    except (ValueError, TypeError):
        raise ValueError("X contains values that are not numbers (for example text categories or None). Encode them "
                         "first, e.g. saturncube.load_dataset(...).prepare(), which handles categories, missing "
                         "values and scaling.") from None
    rows = np.atleast_1d(X)  # checked in blocks: one mask for all of X would cost a quarter of X's size
    if not all(np.isfinite(rows[i:i + 8192]).all() for i in range(0, len(rows), 8192)):
        raise ValueError("X contains NaN or infinite values. Fill or remove them first, e.g. "
                         "saturncube.load_dataset(...).prepare() imputes missing values.")
    return X


def _std_in_chunks(X, mean, rows=8192):
    """Per-feature standard deviation without the X-sized temporary array that X.std() allocates."""
    Z = X.reshape(-1, X.shape[-1])
    total = np.zeros(Z.shape[1], dtype=np.float64)
    for i in range(0, len(Z), rows):
        total += np.square(Z[i:i + rows] - mean, dtype=np.float64).sum(0)
    return np.sqrt(total / len(Z)).astype(np.float32)


def run_rnn(rnn, x, state=None):
    """rnn(x, state), with a workaround for https://github.com/pytorch/pytorch/issues/210121: on Apple Silicon a CPU
    nn.LSTM with batch size 1 and gradients off raises "could not create a primitive" unless oneDNN is disabled."""
    one_row = x.dim() == 2 or x.shape[0 if rnn.batch_first else 1] == 1
    if (isinstance(rnn, nn.LSTM) and one_row and x.device.type == "cpu" and not torch.is_grad_enabled()
            and sys.platform == "darwin" and platform.machine() == "arm64"):
        with torch.backends.mkldnn.flags(enabled=False):
            return rnn(x, state)
    return rnn(x, state)


class BaseModel:
    """One interface for every model: fit / predict / evaluate / save / module.

    Subclasses implement build(d_in, d_out) -> nn.Module. Models that are not
    trained by gradient descent (e.g. ELM) override _fit().
    """

    name = "base"
    family = "vector"

    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj._init_args = (args, kwargs)  # lets load() rebuild the same object
        return obj

    def __init__(self, input_dim=None, output_dim=None, task="auto", lr=None,
                 epochs=60, batch_size=64, weight_decay=0.0, normalize=True,
                 patience="auto", device=None, seed=None, verbose=False,
                 optimizer="adam", optimizer_kwargs=None, classes=None, strategies=None, val_split=0.1,
                 class_weight=None, clip_grad_norm=None, track_gradients=True):
        if task not in ("auto", "classification", "regression"):
            raise ValueError("task must be 'auto', 'classification' or 'regression'")
        self.input_dim, self.output_dim, self.task = input_dim, output_dim, task
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.weight_decay, self.normalize = weight_decay, normalize
        if not (patience is None or patience == "auto" or (isinstance(patience, (int, np.integer))
                                                          and not isinstance(patience, bool) and patience >= 1)):
            raise ValueError("patience must be None (off), 'auto' (10 for regression, off for classification) "
                             "or a positive integer")
        self.patience, self.verbose = patience, verbose
        if not 0 <= val_split < 0.5:
            raise ValueError("val_split must be in [0, 0.5)")
        self.val_split = val_split  # share of training rows held out for early stopping when patience is set
        if not (class_weight is None or class_weight == "balanced" or isinstance(class_weight, (dict, list, tuple, np.ndarray))):
            raise ValueError("class_weight must be None, 'balanced', a {label: weight} dict, or one weight per class")
        self.class_weight = class_weight
        if not (clip_grad_norm is None or (isinstance(clip_grad_norm, (int, float, np.integer, np.floating)) and not isinstance(clip_grad_norm, bool)
                                           and clip_grad_norm > 0)):
            raise ValueError("clip_grad_norm must be None (off) or a positive number: the largest allowed gradient norm")
        self.clip_grad_norm = None if clip_grad_norm is None else float(clip_grad_norm)
        self.track_gradients = bool(track_gradients)   # record gradient norms for training_report(); costs a little time per step
        self._grad_hist = {"mean": [], "max": [], "clipped": [], "steps": []}   # one entry per epoch, filled while training
        self._epoch_grads, self._diverged, self._callbacks = [], None, []
        self._transform = None
        self.class_weight_ = self._cw = None  # per-class weights actually used (set at the first fit)
        self.optimizer, self.optimizer_kwargs = optimizer, dict(optimizer_kwargs or {})
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.seed = seed
        self._declared_classes = None if classes is None else np.unique(classes)
        self.strategies = list(strategies or [])  # continual-learning / distillation plug-ins
        self._module = None
        self.classes_ = None
        self._mu = self._sd = None
        self.history_ = {"loss": [], "val_loss": []}
        self.n_val_, self.best_epoch_, self.stopped_epoch_ = 0, None, None

    # ---- to implement ------------------------------------------------------
    def build(self, d_in, d_out):
        raise NotImplementedError

    # ---- escape hatch --------------------------------------------------------
    @property
    def module(self):
        """The raw torch.nn.Module (available after fit or load)."""
        return self._module

    @property
    def n_params(self):
        return 0 if self._module is None else sum(p.numel() for p in self._module.parameters())

    # ---- data handling -------------------------------------------------------
    @staticmethod
    def _as_x(X):
        X = to_float_array(X)
        return X.reshape(-1, 1) if X.ndim == 1 else X

    def _init(self, X, y):
        y = np.asarray(y)
        if self.task == "auto":
            # integer / bool / string labels -> classification, floats -> regression
            self.task = "classification" if y.dtype.kind in "biuOUS" else "regression"
        d_in = X.shape[-1]
        if self.input_dim not in (None, d_in):
            raise ValueError(f"input_dim={self.input_dim} but X has {d_in} features")
        if self.task == "classification":
            self.classes_ = self._declared_classes if self._declared_classes is not None else np.unique(y)
            d_out = len(self.classes_)
            self._set_class_weight(y)
        else:
            if self.class_weight is not None:
                warnings.warn("class_weight only applies to classification; it is ignored for regression", stacklevel=4)
            d_out = 1 if y.ndim == 1 else y.shape[-1]
        if self.output_dim not in (None, d_out):
            raise ValueError(f"output_dim={self.output_dim} but data implies {d_out}")
        self.input_dim, self.output_dim = d_in, d_out
        if self.normalize:
            axes = tuple(range(X.ndim - 1))  # per-feature statistics (also for 3-D sequences)
            self._mu = X.mean(axes)
            self._sd = _std_in_chunks(X, self._mu)
            self._sd[self._sd < 1e-8] = 1.0
        self._module = self.build(d_in, d_out).to(self.device)
        if hasattr(self._module, "init_from_data"):
            self._module.init_from_data(self._norm(X))

    def _set_class_weight(self, y=None):
        """Per-class loss weights in classes_ order. 'balanced' = n / (k * count), from the labels of the first fit;
        a dict maps labels to weights (missing labels get 1); a sequence gives one weight per class."""
        cw, k = self.class_weight, len(self.classes_)
        if cw is None:
            return
        if type(self)._loss is not BaseModel._loss or type(self)._fit is not BaseModel._fit:
            warnings.warn("%s trains with its own loss, so class_weight is not used" % type(self).__name__, stacklevel=4)
            return
        if isinstance(cw, str):
            if y is None:
                return  # 'balanced' needs labels; prepare() has none
            counts = np.array([(np.asarray(y) == c).sum() for c in self.classes_], dtype=float)
            w = np.where(counts > 0, len(np.asarray(y)) / (k * np.maximum(counts, 1)), 1.0)
        elif isinstance(cw, dict):
            unknown = [c for c in cw if c not in set(self.classes_.tolist())]
            if unknown:
                raise ValueError("class_weight has labels %s that are not among the classes %s" % (unknown, self.classes_.tolist()))
            w = np.array([float(cw.get(c, 1.0)) for c in self.classes_.tolist()])
        else:
            w = np.asarray(cw, dtype=float)
            if w.shape != (k,):
                raise ValueError("class_weight needs one weight per class (%d), got shape %s" % (k, w.shape))
        if not np.all(np.isfinite(w)) or np.any(w < 0) or not w.any():
            raise ValueError("class weights must be finite, non-negative and not all zero")
        self.class_weight_ = w
        self._cw = torch.tensor(w, dtype=torch.float32, device=self.device)

    def _norm(self, X):
        if self.normalize and self._mu is not None:
            X = X - self._mu  # one new array, then divide in place: the caller's X is never modified
            X /= self._sd
        return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(self.device)

    def _normalizes_per_batch(self):
        """True when X can stay raw and be normalized one batch at a time. Models with their own fit, training loop or
        normalization receive the whole normalized array, as before."""
        cls = type(self)
        return (self.normalize and self._mu is not None and cls.fit is BaseModel.fit and cls._fit is BaseModel._fit
                and cls._norm is BaseModel._norm)

    def _batch_normalizer(self):
        mu = torch.as_tensor(self._mu, dtype=torch.float32, device=self.device)
        sd = torch.as_tensor(self._sd, dtype=torch.float32, device=self.device)
        return lambda x: (x - mu) / sd

    def _forward_rows(self, X):
        """Outputs for raw rows. The default normalization is applied 4096 rows at a time, so no normalized copy of
        all of X is made."""
        X = self._as_x(X)
        if type(self)._norm is not BaseModel._norm:
            return self._outputs(self._norm(X))
        return torch.cat([self._outputs(self._norm(X[i:i + 4096])) for i in range(0, max(len(X), 1), 4096)])

    def _encode(self, y):
        y = np.asarray(y)
        if self.task == "classification":
            idx = np.clip(np.searchsorted(self.classes_, y), 0, len(self.classes_) - 1)
            if not np.all(self.classes_[idx] == y):
                raise ValueError("y contains labels not seen when the model was first fitted")
            return torch.from_numpy(idx).long().to(self.device)
        y = y.astype(np.float32)
        return torch.from_numpy(y.reshape(len(y), -1) if y.ndim <= 2 else y).to(self.device)

    def _loss(self, out, y):
        if self.task == "classification":
            if out.dim() == 3:  # per-step outputs of sequence models
                out, y = out.reshape(-1, out.shape[-1]), y.reshape(-1)
            return F.cross_entropy(out, y, weight=self._cw)
        return F.mse_loss(out, y)

    # ---- training ------------------------------------------------------------
    def fit(self, X, y, epochs=None, val_data=None, callbacks=None):
        X = self._as_x(X)
        if len(X) == 0:
            raise ValueError("fit() needs at least one training row, but X is empty (shape %s)" % (tuple(X.shape),))
        if self._module is None:
            self._init(X, y)
        transform = None
        if self._normalizes_per_batch():  # shares X's memory unless it is read-only or not contiguous
            Xt, transform = torch.from_numpy(np.require(X, np.float32, ["C", "W"])).to(self.device), self._batch_normalizer()
        else:
            Xt = self._norm(X)
        yt = self._encode(y)
        val = None
        if val_data is not None:
            val = (self._norm(self._as_x(val_data[0])), self._encode(val_data[1]))
        self._callbacks = list(callbacks or [])
        self._transform = transform
        for cb in self._callbacks:
            cb.on_train_begin(self)
        try:
            self._fit(Xt, yt, epochs or self.epochs, val)
        finally:
            for cb in self._callbacks:
                cb.on_train_end(self)
            self._callbacks, self._transform = [], None
        return self

    def _epoch_end(self, epoch, logs):
        """Tell every callback that an epoch finished (see TrainingCallback)."""
        for cb in self._callbacks:
            cb.on_epoch_end(self, epoch, logs)

    def prepare(self, input_dim, output_dim, task="regression", classes=None):
        """Build the network without data (needed by meta-learners and transfer learning)."""
        self.task, self.input_dim, self.output_dim, self.normalize = task, input_dim, output_dim, False
        if task == "classification":
            self.classes_ = np.arange(output_dim) if classes is None else np.asarray(classes)
            self._set_class_weight(None)
        self._module = self.build(input_dim, output_dim).to(self.device)
        return self

    def _train_batch(self, m, opt, xb, yb):
        """One optimisation step; returns the batch loss as a float.
        Override for learning rules that do not use ordinary backpropagation."""
        for s in self.strategies:  # e.g. replay adds stored samples to the batch
            xb, yb = s.before_batch(xb, yb)
        if getattr(opt, "needs_per_sample", False):  # natural gradient
            return opt.step_per_sample(self, m, xb, yb)

        def closure():
            opt.zero_grad()
            loss = self._loss(m(xb), yb)
            aux = getattr(m, "aux_loss", None)  # e.g. MoE load balancing
            if aux is not None:
                loss = loss + aux
            for s in self.strategies:  # e.g. EWC / LwF / distillation penalties
                loss = loss + s.penalty(self, m, xb)
            loss.backward()
            self._record_grad(m)
            return loss
        if isinstance(opt, torch.optim.LBFGS) or getattr(opt, "uses_closure", False):
            return opt.step(closure).item()
        loss = closure()
        opt.step()
        return loss.item()

    def _record_grad(self, m):
        """Measure the gradient norm (and clip it if clip_grad_norm is set). Called after backward, before the optimiser step."""
        if not self.track_gradients and self.clip_grad_norm is None:
            return
        limit = self.clip_grad_norm if self.clip_grad_norm is not None else float("inf")
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=limit)       # returns the norm before clipping
        self._epoch_grads.append(norm.detach())

    def _finish_epoch_grads(self):
        grads, self._epoch_grads = self._epoch_grads, []
        if grads:
            g = torch.stack([x.reshape(()) for x in grads]).float()
            finite = g[torch.isfinite(g)]
            self._grad_hist["mean"].append(float(finite.mean()) if len(finite) else float("nan"))
            self._grad_hist["max"].append(float(finite.max()) if len(finite) else float("nan"))
            self._grad_hist["clipped"].append(int((g > self.clip_grad_norm).sum()) if self.clip_grad_norm is not None else 0)
            self._grad_hist["steps"].append(len(g))

    def training_report(self):
        """A TrainingReport: losses, gradient norms, clipping, divergence and descriptive observations for this model's training."""
        h = self.history_ or {}
        loss, val = list(h.get("loss", [])), list(h.get("val_loss", []))
        if not loss and not self._diverged:
            return TrainingReport({"status": "not trained"})
        gh, obs = self._grad_hist, []
        grad = None
        if gh["mean"]:
            means = [x for x in gh["mean"] if np.isfinite(x)]
            typical = float(np.median(means)) if means else float("nan")
            largest = float(max([x for x in gh["max"] if np.isfinite(x)] or [float("nan")]))
            grad = {"typical": typical, "max": largest, "last_epoch_mean": gh["mean"][-1], "steps": int(sum(gh["steps"])),
                    "clipped_steps": int(sum(gh["clipped"])), "per_epoch_mean": list(gh["mean"]), "per_epoch_max": list(gh["max"])}
            if typical > 0 and np.isfinite(largest) and largest / typical > GRAD_SPIKE_RATIO:
                obs.append("the largest gradient norm (%.4g) is %.0f times the typical one (%.4g); gradient spikes (flagged above %g times)" % (largest, largest / typical, typical, GRAD_SPIKE_RATIO))
        for i in range(1, len(loss)):
            best_before = min(loss[:i])
            if np.isfinite(loss[i]) and best_before > 0 and loss[i] > LOSS_JUMP_FACTOR * best_before and loss[i] > 1e-3:
                obs.append("the training loss rose from %.4g to %.4g at epoch %d (flagged above %g times the best earlier epoch)" % (best_before, loss[i], i + 1, LOSS_JUMP_FACTOR))
                break
        status = "diverged (loss became NaN or infinite)" if self._diverged else "ok"
        return TrainingReport({"status": status, "epochs_run": len(loss), "best_epoch": self.best_epoch_, "loss_first": loss[0] if loss else None,
                               "loss_last": loss[-1] if loss else None, "loss_min": min(loss) if loss else None,
                               "val_loss_last": val[-1] if val else None, "val_loss_min": min(val) if val else None,
                               "grad_norm": grad, "clip_grad_norm": self.clip_grad_norm, "diverged": self._diverged, "observations": obs})

    def partial_fit(self, X, y):
        """One epoch on new data (online / incremental learning). Never holds rows out for early stopping."""
        self._auto_val = False
        try:
            return self.fit(X, y, epochs=1)
        finally:
            self._auto_val = True

    def learn_task(self, X, y, epochs=None):
        """Train on one task, then let strategies consolidate (EWC Fisher, LwF snapshot, replay buffer)."""
        self.fit(X, y, epochs=epochs)
        Xt, yt = self._norm(self._as_x(X)), self._encode(y)
        for s in self.strategies:
            s.after_task(self, Xt, yt)
        return self

    _auto_val = True

    def _patience(self):
        """Epochs without validation improvement before stopping: the given value; for 'auto', 10 on regression
        and off (None) on classification. Valid once the task is known (after the first fit starts)."""
        if self.patience == "auto":
            return 10 if self.task == "regression" else None
        return self.patience

    def _holdout(self, Xt, yt, loud=True, min_val=0):
        """Hold val_split of the rows out for early stopping: (Xtrain, ytrain, (Xval, yval)) or None if impossible.
        Classification is stratified (every class keeps at least one training row); the draw uses torch's RNG, so
        it follows `seed`."""
        n = len(Xt)
        if min_val and n * self.val_split < min_val:  # too small to be a trustworthy stopping signal: draw nothing
            return None
        if n < 20:
            if loud:
                warnings.warn("only %d rows: too few for an automatic validation split, so patience has no effect"
                              % n, stacklevel=4)
            return None
        if self.task == "classification" and yt.dim() == 1:
            parts = []
            for c in torch.unique(yt):
                idx = (yt == c).nonzero().flatten()
                idx = idx[torch.randperm(len(idx), device=idx.device)]
                parts.append(idx[:min(int(round(len(idx) * self.val_split)), len(idx) - 1)])
            val_idx = torch.cat(parts)
        else:
            val_idx = torch.randperm(n, device=Xt.device)[:max(1, int(round(n * self.val_split)))]
        if len(val_idx) == 0:
            if loud:
                warnings.warn("no rows could be held out for validation, so patience has no effect", stacklevel=4)
            return None
        keep = torch.ones(n, dtype=torch.bool, device=Xt.device)
        keep[val_idx] = False
        return Xt[keep], yt[keep], (Xt[val_idx], yt[val_idx])

    def _fit(self, Xt, yt, epochs, val):
        m = self._module
        transform = self._transform  # set by fit() when Xt is still raw
        patience = self._patience()
        explicit = self.patience != "auto"  # the default 'auto' never warns; an explicit request does
        if val is None and patience is not None and self._auto_val:
            if self.val_split:
                held = self._holdout(Xt, yt, loud=explicit, min_val=0 if explicit else AUTO_MIN_VAL_ROWS)
                if held is not None:
                    Xt, yt, val = held
                    if transform is not None:
                        val = (transform(val[0]), val[1])
            elif explicit:
                warnings.warn("patience has no effect without validation data: pass val_data= or set val_split > 0",
                              stacklevel=3)
        self.n_val_, self.best_epoch_ = (0 if val is None else len(val[0])), None
        opt = make_optimizer(self.optimizer, m.parameters(), self.lr, self.weight_decay,
                             module=m, **self.optimizer_kwargs)
        n, best, wait, best_state = len(Xt), float("inf"), 0, None
        self._diverged, last_finite = None, float("nan")
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(n, device=Xt.device)
            total = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 2 and n > 1:  # BatchNorm needs >1 sample
                    continue
                xb = Xt[idx] if transform is None else transform(Xt[idx])
                loss = self._train_batch(m, opt, xb, yt[idx])
                if not math.isfinite(loss):
                    self._diverged = {"epoch": ep, "step": i // self.batch_size, "loss": "NaN" if math.isnan(loss) else "infinite", "last_finite_loss": last_finite}
                    self._finish_epoch_grads()
                    raise TrainingDivergedError(
                        "training diverged: the loss became %s at epoch %d, step %d (the last finite batch loss was %.4g). Things to try: a smaller "
                        "learning rate (for example lr=1e-4), gradient clipping (clip_grad_norm=1.0), checking the inputs for extreme values, and for "
                        "a stacked architecture fewer or shallower blocks. model.training_report() shows the gradient norms recorded before this point."
                        % (self._diverged["loss"], ep + 1, self._diverged["step"] + 1, last_finite))
                last_finite = loss
                total += loss * len(idx)
            self._finish_epoch_grads()
            self.history_["loss"].append(total / n)
            self.stopped_epoch_ = ep
            if val is not None:
                with torch.no_grad():
                    v = self._loss(self._outputs(val[0]), val[1]).item()
                self.history_["val_loss"].append(v)
                if patience is not None:
                    if v < best - 1e-9:
                        best, wait, self.best_epoch_ = v, 0, ep
                        best_state = {k: t.clone() for k, t in m.state_dict().items()}
                    else:
                        wait += 1
                        if wait >= patience:
                            break
            logs = {"loss": self.history_["loss"][-1]}
            if val is not None and len(self.history_["val_loss"]) > ep:
                logs["val_loss"] = self.history_["val_loss"][-1]
            self._epoch_end(ep, logs)
            if self.verbose and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
                msg = f"epoch {ep + 1}/{epochs} loss={self.history_['loss'][-1]:.4f}"
                if val is not None:
                    msg += f" val_loss={self.history_['val_loss'][-1]:.4f}"
                print(msg)
        if best_state is not None:
            m.load_state_dict(best_state)

    # ---- inference -----------------------------------------------------------
    def _outputs(self, Xt):
        self._module.eval()
        with torch.no_grad():
            return torch.cat([self._module(Xt[i:i + 4096]) for i in range(0, len(Xt), 4096)])

    def _check_fitted(self):
        if self._module is None:
            raise RuntimeError("model is not fitted yet; call fit() or load() first")

    def predict_proba(self, X):
        self._check_fitted()
        if self.task != "classification":
            raise ValueError("predict_proba is only defined for classification")
        return F.softmax(self._forward_rows(X), dim=-1).cpu().numpy()

    def predict(self, X):
        self._check_fitted()
        out = self._forward_rows(X)
        if self.task == "classification":
            return self.classes_[out.argmax(-1).cpu().numpy()]
        out = out.cpu().numpy()
        return out[..., 0] if out.shape[-1] == 1 else out

    def evaluate(self, X, y):
        self._check_fitted()
        out, yt = self._forward_rows(X), self._encode(y)
        loss = self._loss(out, yt).item()
        if self.task == "classification":
            return {"loss": loss, "accuracy": (out.argmax(-1) == yt).float().mean().item()}
        mse = F.mse_loss(out, yt).item()
        var = yt.reshape(-1, yt.shape[-1]).var(0, unbiased=False).mean().item()
        return {"loss": loss, "mse": mse, "rmse": mse ** 0.5, "r2": 1 - mse / max(var, 1e-12)}

    # ---- persistence ---------------------------------------------------------
    def save(self, path):
        self._check_fitted()
        args, kwargs = self._init_args
        kwargs = {k: v for k, v in kwargs.items() if k != "strategies"}
        torch.save({
            "cls": type(self).__name__, "init_args": (args, kwargs),
            "state": self._module.state_dict(), "task": self.task,
            "dims": (self.input_dim, self.output_dim), "classes": self.classes_,
            "norm": (self._mu, self._sd), "class_weight_": self.class_weight_,
        }, path)

    @classmethod
    def load(cls, path, device=None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        args, kwargs = ck["init_args"]
        if device is not None:
            kwargs = {**kwargs, "device": device}
        obj = cls(*args, **kwargs)
        obj.task, obj.classes_ = ck["task"], ck["classes"]
        obj.input_dim, obj.output_dim = ck["dims"]
        obj._mu, obj._sd = ck["norm"]
        if ck.get("class_weight_") is not None:
            obj.class_weight_ = ck["class_weight_"]
            obj._cw = torch.tensor(obj.class_weight_, dtype=torch.float32, device=obj.device)
        obj._module = obj.build(*ck["dims"]).to(obj.device)
        obj._module.load_state_dict(ck["state"])
        return obj

    def __repr__(self):
        return (f"{type(self).__name__}(task={self.task}, input_dim={self.input_dim}, "
                f"output_dim={self.output_dim}, params={self.n_params})")
