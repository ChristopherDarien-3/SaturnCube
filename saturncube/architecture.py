"""Architecture builder: stack existing sequence blocks into one model, with checks that run before any training.

``Architecture(blocks=[...])`` is an ordinary SaturnCube model (``fit / predict / evaluate / save / load``, usable in
``sc.benchmark``). Each block is a registered sequence model used as a building block: its core is taken from the
model's ``make_core()``, so every sequence and attention model that is built on the shared ``Core`` interface can be
stacked. All blocks work on the same ``(batch, steps, hidden)`` tensor.

The checks are measured, not declared: at construction the stack is run once on small random input to record each
block's output shape and parameter count, and causality is probed by perturbing the later steps and seeing whether
earlier outputs change.
"""
from __future__ import annotations

import difflib
import inspect
import json
import pickle

import torch
import torch.nn as nn

from ._docs import summary_of
from .base import HIDDEN_ALIASES, REGISTRY, BaseModel, model_options, option_hint, register, resolve_model
from .sequence import Core, _CoreModel

_PROBE_B, _PROBE_T, _PROBE_SPLIT = 3, 16, 8  # batch, steps, first perturbed step of the probe
_RESERVED = set(inspect.signature(BaseModel.__init__).parameters) - {"self"}
_RESERVED |= {"hidden", "readout", "vocab_size", "tbptt", "tie_embeddings"}


_CUSTOM = {}  # name -> factory(hidden, **options) -> nn.Module, filled by register_block


def register_block(name, factory=None, replace=False):
    """Register a custom block under a name, so that `Architecture(blocks=[name])` can use it and a saved model can be
    loaded again by name (the module that calls this must be imported before loading). The factory takes the hidden size
    and the block's options and returns an nn.Module mapping (batch, steps, hidden) to (batch, steps, width).
    Usable as a decorator: ``@sc.register_block("my_block")``."""
    if factory is None:
        return lambda fn: (register_block(name, fn, replace), fn)[1]
    if not isinstance(name, str) or not name or name.lower() in REGISTRY:
        raise ValueError("block name %r must be a non-empty string that is not already a registered model name" % (name,))
    if name in _CUSTOM and not replace and _CUSTOM[name] is not factory:
        raise ValueError("a block named %r is already registered; pass replace=True to replace it" % name)
    if not callable(factory):
        raise TypeError("a block factory must be callable: hidden -> nn.Module")
    _CUSTOM[name] = factory
    return factory


def available_blocks():
    """Names that can be used as blocks: the sequence and attention models built on the shared core interface (RNNs,
    state-space models, convolutions, transformers, ...) and any block added with register_block."""
    built_in = (n for n, c in REGISTRY.items()
                if isinstance(c, type) and issubclass(c, _CoreModel) and not getattr(c, "is_architecture", False))
    return sorted(set(built_in) | set(_CUSTOM))


class StackCore(Core):
    """Runs the blocks one after another; a Linear adapter follows a block whose width differs from `hidden`."""
    recurrent = False  # state is not carried across a stack, so truncated BPTT does not apply

    def __init__(self, blocks, adapters, out_dim):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.adapters = nn.ModuleDict({str(i): a for i, a in adapters.items()})
        self.out_dim = out_dim
        self.no_all = any(getattr(b, "no_all", False) for b in blocks)

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            x = block(x)
            if str(i) in self.adapters:
                x = self.adapters[str(i)](x)
        return x

    def pool(self, y, mode):
        last = self.blocks[-1]
        return last.pool(y, mode) if isinstance(last, Core) else super().pool(y, mode)


def _signature_options(function, skip=1):
    """{name: default} of a callable's options, skipping its first `skip` parameters; None if it takes **kwargs (anything goes)."""
    options = {}
    try:
        params = list(inspect.signature(function).parameters.values())[skip:]
    except (TypeError, ValueError):
        return None
    for p in params:
        if p.kind is p.VAR_KEYWORD:
            return None
        if p.kind is not p.VAR_POSITIONAL:
            options[p.name] = None if p.default is p.empty else p.default
    return options


def _block_options(cls):
    """{name: default} of the options a registered block accepts. The settings that belong on Architecture itself
    (hidden, readout, training options, ...) are not block options."""
    return {k: v for k, v in model_options(cls).items() if k not in _RESERVED}


def _check_options(where, name, given, valid):
    """Raise a ValueError that names the block, the unknown option, a likely intended one and the valid list."""
    for key in given:
        if key in valid:
            continue
        hint = option_hint(key, valid)
        if key in HIDDEN_ALIASES:
            hint = " The width is set once on Architecture(hidden=...), not per block."
        raise ValueError("%s: unknown option %r for block %r.%s Valid options: %s. See sc.describe_block(%r)."
                         % (where, key, name, hint, ", ".join(valid) if valid else "none", name))


def describe_block(name, show=True):
    """Describe a block: what it is, the options it accepts with their defaults, and what is set on Architecture instead.
    Returns the text (and prints it unless show=False)."""
    if isinstance(name, str) and name in _CUSTOM:
        fn = _CUSTOM[name]
        options = _signature_options(fn, 1)
        first = ((fn.__doc__ or "").strip().split("\n\n")[0] or "a custom block").replace("\n", " ")
        title, source = name, "custom block (sc.register_block)"
    else:
        label, factory = _parse_spec(0, name)
        cls = resolve_model(name)
        options, first, title, source = _block_options(cls), summary_of(cls) or "a sequence block", cls.__dict__.get("name", name), "registered block"
    lines = ["%s: %s" % (title, first.rstrip(".")), "(%s)" % source, ""]
    if options is None:
        lines.append("Options: this custom block accepts any keyword options (its factory takes **kwargs).")
    elif options:
        width = max(len(k) for k in options)
        lines.append("Options (give them as (%r, {\"option\": value})):" % title)
        for k, v in options.items():
            lines.append("  %s  %-6s default %r" % (k.ljust(width), type(v).__name__ if v is not None else "any", v))
    else:
        lines.append("Options: none; the width is the only setting.")
    lines += ["", "Set once on Architecture, not on a block: hidden (the width), readout, vocab_size, validate, adapt and the training options "
                  "(lr, epochs, batch_size, seed, ...)."]
    text = "\n".join(lines)
    if show:
        print(text)
    return text


def _jsonable(value):
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


def _label(name, kwargs):
    if not kwargs:
        return name
    return "%s(%s)" % (name, ", ".join("%s=%r" % kv for kv in kwargs.items()))


def _parse_spec(i, spec):
    """One entry of `blocks` -> (label, factory(hidden) -> nn.Module)."""
    where = "blocks[%d]" % i
    kwargs = {}
    if isinstance(spec, (tuple, list)):
        if len(spec) != 2 or not isinstance(spec[1], dict):
            raise ValueError("%s: use a name, a class, a function, or a (name, {options}) pair; got %r" % (where, spec))
        spec, kwargs = spec[0], dict(spec[1])
    if isinstance(spec, nn.Module):
        raise TypeError("%s: pass a function hidden -> nn.Module, not a module instance (it could not be rebuilt "
                        "for every fit)" % where)
    if isinstance(spec, str) and spec in _CUSTOM:
        known = _signature_options(_CUSTOM[spec], 1)
        if known is not None:
            _check_options(where, spec, kwargs, known)

        def custom(hidden, fn=_CUSTOM[spec], kwargs=kwargs):
            return fn(hidden, **kwargs)
        return _label(spec, kwargs), custom
    if isinstance(spec, str) or isinstance(spec, type):
        try:
            cls = resolve_model(spec)
        except ValueError as e:
            close = difflib.get_close_matches(str(spec).lower(), available_blocks(), n=3)
            hint = " (did you mean %s?)" % ", ".join(map(repr, close)) if close else ""
            raise ValueError("%s: unknown block %r%s; see sc.available_blocks(). A custom block must be registered with "
                             "sc.register_block (when loading a saved model, import the module that registers it first)"
                             % (where, spec, hint)) from e
        if not (issubclass(cls, _CoreModel) and not getattr(cls, "is_architecture", False)):
            raise ValueError("%s: %r cannot be used as a block. Blocks are the sequence and attention models built on "
                             "the shared core interface; see sc.available_blocks()" % (where, cls.name))
        bad = sorted(set(kwargs) & _RESERVED)
        if bad:
            raise ValueError("%s: %s belongs on Architecture(...), not on a block (a block takes only its own "
                             "options, such as n_layers or kernel_size)" % (where, ", ".join(map(repr, bad))))
        _check_options(where, cls.__dict__.get("name", getattr(cls, "name", cls.__name__)), kwargs, _block_options(cls))
        label = _label(cls.__dict__["name"] if "name" in cls.__dict__ else cls.__name__, kwargs)

        def factory(hidden, cls=cls, kwargs=kwargs):
            return cls(hidden=hidden, **kwargs).make_core()
        return label, factory
    if callable(spec):
        if kwargs:
            raise ValueError("%s: options for a function block belong inside the function" % where)
        return getattr(spec, "__name__", "custom"), spec
    raise TypeError("%s: expected a name, class, function or (name, options) pair, not %s" % (where, type(spec).__name__))


def _probe(module, hidden, generator):
    """Run `module` on small random input. Returns (output length, output width, causal). causal is True when
    perturbing steps from _PROBE_SPLIT onward leaves the outputs for earlier steps unchanged; a module whose output
    does not have one row per input step is not causal in this sense."""
    x = torch.randn(_PROBE_B, _PROBE_T, hidden, generator=generator)
    x2 = x.clone()
    x2[:, _PROBE_SPLIT:] += torch.randn(_PROBE_B, _PROBE_T - _PROBE_SPLIT, hidden, generator=generator)
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            y, y2 = module(x), module(x2)
    finally:
        module.train(was_training)
    if y.ndim != 3 or y.shape[0] != _PROBE_B:
        raise ValueError("expected output of shape (batch, steps, width), got %s" % (tuple(y.shape),))
    keeps_length = y.shape[1] == _PROBE_T
    causal = bool(keeps_length and torch.allclose(y[:, :_PROBE_SPLIT], y2[:, :_PROBE_SPLIT], atol=1e-4, rtol=1e-3))
    return y.shape[1], y.shape[2], causal


@register("architecture", family="sequence")
class Architecture(_CoreModel):
    """Stack sequence blocks (RNNs, state-space models, convolutions, attention, ...) into one model. Blocks are
    registry names, classes, (name, options) pairs or functions hidden -> nn.Module, e.g. blocks=["mamba",
    ("transformer_encoder", {"n_heads": 4}), "gru"]. With validate=True the stack is dry-run at construction to
    record shapes and test causality, and mistakes (unknown block, width mismatch, per-step output from a block that
    pools, next-token training with a non-causal block) raise at once with the block named."""
    is_architecture = True
    readouts = ("last", "mean", "all", "max")

    def __init__(self, blocks, hidden=32, readout="last", vocab_size=None, validate=True, adapt=True, **kw):
        if not isinstance(blocks, (list, tuple)) or not blocks:
            raise ValueError("blocks must be a non-empty list, e.g. blocks=['gru', 'mamba']")
        if kw.get("tbptt"):
            raise ValueError("tbptt does not apply to a stack of blocks (state is not carried across blocks)")
        super().__init__(hidden=hidden, readout=readout, vocab_size=vocab_size, **kw)
        self.blocks, self.validate, self.adapt = list(blocks), bool(validate), bool(adapt)
        self._parsed = [_parse_spec(i, s) for i, s in enumerate(self.blocks)]
        self.block_info_, self.notes_, self.causal_ = [], [], None
        if self.validate:
            with torch.random.fork_rng():  # the dry run must not change the model's random initialisation
                core, info, notes = self._assemble(probe=True)
            self.block_info_, self.notes_ = info, notes
            self.causal_ = info[-1]["stack_causal"]
            if readout == "all" and (core.no_all or not self._all_keep_length(info)):
                bad = [b["label"] for b in info if not b["keeps_length"]]
                raise ValueError("readout='all' needs one output per step, but %s does not give that; use "
                                 "readout='last', 'mean' or 'max'" % ", ".join(bad or ["a block"]))

    # ---- building ---------------------------------------------------------------
    @staticmethod
    def _all_keep_length(info):
        return all(b["keeps_length"] for b in info)

    def _assemble(self, probe):
        """Build a fresh StackCore. With probe=True also measure causality; returns (core, info, notes)."""
        gen = torch.Generator().manual_seed(0)
        hidden, blocks, adapters, info, notes = self.hidden, [], {}, [], []
        for i, (label, factory) in enumerate(self._parsed):
            try:
                block = factory(hidden)
            except Exception as e:
                raise ValueError("blocks[%d] (%s) could not be built with hidden=%d: %s" % (i, label, hidden, e)) from e
            if not isinstance(block, nn.Module):
                raise TypeError("blocks[%d] (%s) must produce an nn.Module, got %s" % (i, label, type(block).__name__))
            try:
                length, width, causal = _probe(block, hidden, gen)
            except Exception as e:
                raise ValueError("blocks[%d] (%s) failed a dry run on input of width %d: %s" % (i, label, hidden, e)) from e
            adapter = None
            if i < len(self._parsed) - 1 and width != hidden:
                if not self.adapt:
                    raise ValueError("blocks[%d] (%s) outputs width %d but the next block expects %d; use adapt=True "
                                     "to insert a linear projection, or change the block" % (i, label, width, hidden))
                adapters[i] = nn.Linear(width, hidden)
                adapter = (width, hidden)
                notes.append("inserted Linear(%d -> %d) after blocks[%d] (%s)" % (width, hidden, i, label))
            if length != _PROBE_T:
                notes.append("blocks[%d] (%s) outputs %d steps for %d input steps (a fixed number of latent/summary "
                             "vectors); blocks after it see those, and per-step output is not possible"
                             % (i, label, length, _PROBE_T))
            blocks.append(block)
            info.append({"index": i, "label": label, "params": sum(p.numel() for p in block.parameters()),
                         "out_width": width, "out_steps": length, "keeps_length": length == _PROBE_T,
                         "causal": causal, "adapter": adapter})
        core = StackCore(blocks, adapters, info[-1]["out_width"])
        if probe:
            _, _, stack_causal = _probe(core, hidden, gen)
            for row in info:
                row["stack_causal"] = stack_causal
        return core, info, notes

    def make_core(self):
        return self._assemble(probe=False)[0]

    # ---- checks that need the whole stack ---------------------------------------
    def _require_causal(self, what):
        if self.validate and not self.causal_:
            bad = [b["label"] for b in self.block_info_ if not b["causal"]]
            raise ValueError("%s needs a causal stack (step t must not see later steps), but %s %s not causal. Use "
                             "causal blocks (rnn, lstm, gru, mamba, s4, tcn, transformer_decoder, ...), or set "
                             "causal=True on attention blocks" % (what, ", ".join(bad) or "the stack",
                                                                    "is" if len(bad) == 1 else "are"))

    def fit(self, X, y=None, epochs=None, val_data=None, callbacks=None):
        if y is None:
            self._require_causal("next-token prediction")
        return super().fit(X, y, epochs=epochs, val_data=val_data, callbacks=callbacks)

    def generate(self, prompt, n_new=10, **options):
        self._require_causal("generate")
        return super().generate(prompt, n_new=n_new, **options)

    # ---- configuration -----------------------------------------------------------
    CONFIG_FORMAT = "saturncube.architecture/1"

    def to_config(self):
        """A JSON-compatible dict that rebuilds this architecture with ``Architecture.from_config``. Blocks must be named
        (registry names, classes, or register_block names); a function block cannot be written down by name."""
        blocks = []
        for i, spec in enumerate(self.blocks):
            options = {}
            if isinstance(spec, (tuple, list)):
                spec, options = spec[0], dict(spec[1])
            if isinstance(spec, type):
                if "name" not in spec.__dict__:
                    raise ValueError("blocks[%d] (%s) is a class that is not registered, so it has no name to store" % (i, spec.__name__))
                spec = spec.__dict__["name"]
            if not isinstance(spec, str):
                raise ValueError("blocks[%d] (%s) is a function, which a config cannot store; give it a name with "
                                 "sc.register_block and use that name" % (i, self._parsed[i][0]))
            blocks.append([spec, options] if options else spec)
        config = {"format": self.CONFIG_FORMAT, "blocks": blocks, "hidden": self.hidden, "readout": self.readout,
                  "vocab_size": self.vocab_size, "validate": self.validate, "adapt": self.adapt}
        for key, value in self._init_args[1].items():
            if key not in config and key != "blocks":
                config[key] = value
        bad = [k for k, v in config.items() if not _jsonable(v)]
        if bad:
            raise ValueError("these settings are not JSON-compatible: %s" % ", ".join(map(repr, bad)))
        return json.loads(json.dumps(config))

    @classmethod
    def from_config(cls, config):
        """Rebuild an architecture written by ``to_config`` (untrained: weights are not part of a config)."""
        config = dict(config)
        fmt = config.pop("format", cls.CONFIG_FORMAT)
        if fmt != cls.CONFIG_FORMAT:
            raise ValueError("unsupported config format %r (this version reads %r)" % (fmt, cls.CONFIG_FORMAT))
        if "blocks" not in config:
            raise ValueError("a config needs a 'blocks' list")
        return cls(**config)

    def save(self, path):
        """Save weights and settings. A block given as a lambda or a function defined inside another function cannot
        be rebuilt on load; that is refused here, naming the block, before anything is written."""
        for i, spec in enumerate(self.blocks):
            try:
                pickle.dumps(spec)
            except Exception as e:
                raise ValueError("blocks[%d] (%s) cannot be saved: a lambda or a function defined inside another function "
                                 "cannot be rebuilt on load. Define it at module level in an importable module, or use a "
                                 "registered block name. Nothing was written." % (i, self._parsed[i][0])) from e
        return super().save(path)

    # ---- reporting ---------------------------------------------------------------
    def summary(self, show=True):
        """A table of the stack: block, parameters, output shape (measured on a dry run), and notes. Returns the text."""
        if not self.block_info_:  # validate=False: measure now, without touching the random state
            with torch.random.fork_rng():
                _, info, notes = self._assemble(probe=True)
            self.block_info_, self.notes_, self.causal_ = info, notes, info[-1]["stack_causal"]
        rows = [("#", "block", "params", "output (batch, steps, width)", "causal")]
        for b in self.block_info_:
            steps = "steps" if b["keeps_length"] else str(b["out_steps"])
            rows.append((str(b["index"]), b["label"], "{:,}".format(b["params"]),
                         "(B, %s, %d)" % (steps, b["out_width"]), "yes" if b["causal"] else "no"))
            if b["adapter"]:
                rows.append(("", "  Linear adapter", "{:,}".format(b["adapter"][0] * b["adapter"][1] + b["adapter"][1]),
                             "(B, steps, %d)" % b["adapter"][1], ""))
        widths = [max(len(r[c]) for r in rows) for c in range(5)]
        lines = ["  ".join(cell.ljust(widths[c]) for c, cell in enumerate(r)).rstrip() for r in rows]
        lines.insert(1, "  ".join("-" * w for w in widths))
        lines.append("")
        lines.append("hidden=%d, readout=%r, stack causal: %s" % (self.hidden, self.readout, "yes" if self.causal_ else "no"))
        if self._module is not None:
            lines.append("total parameters (embedding + blocks + head): {:,}".format(self.n_params))
        else:
            lines.append("embedding and head sizes depend on the data; fit (or prepare) the model to see the total")
        lines.append("shapes measured on a dry run with %d random steps" % _PROBE_T)
        lines += ["note: " + n for n in self.notes_]
        text = "\n".join(lines)
        if show:
            print(text)
        return text
