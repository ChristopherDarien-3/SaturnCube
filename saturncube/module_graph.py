"""A named-slot module container for research models that are not a sequential stack.

``ModuleGraph(encoder=..., target=..., predictor=..., head=...)`` keeps modules under names as real submodules, so
``graph.encoder``, ``parameters()``, ``state_dict()``, ``to()``, ``train()`` and ``eval()`` all reach them. On top of
``nn.Module`` it adds what a non-sequential research model needs: a measured interface check (every slot runs once
on a sample, then each connected source's output is compared with its target's input), per-slot optimizer parameter
groups with their own learning rates, and freezing a slot such as a target network.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _check_name(name):
    """A slot name must be a string identifier that does not start with '_' (nn.Module owns those names)."""
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
        raise ValueError("slot name %r must be a string identifier that does not start with '_'" % (name,))


def _same_shape(a, b, batch_dim):
    """True when shapes `a` and `b` are equal ignoring one dimension: the batch, whose size may differ."""
    if len(a) != len(b):
        return False
    if not a:
        return True
    skip = batch_dim % len(a)
    return all(x == y for i, (x, y) in enumerate(zip(a, b)) if i != skip)


class ModuleGraph(nn.Module):
    """Named slots of modules, with measured interface checks and per-slot parameter groups.

    Slots are ordinary submodules in insertion order: ``graph.encoder`` and ``graph["encoder"]`` are the same module
    and ``list(graph)`` gives the names in the order they were added. ``connect`` declares that one slot's output
    feeds another's input, and ``validate`` runs every slot once on a sample and checks those connections shape by
    shape. ``groups`` builds optimizer parameter groups (one per slot, with an optional learning rate) and
    ``freeze`` turns a slot's gradients off, for a target network or a fixed encoder.

    Example::

        graph = ModuleGraph(encoder=encoder, predictor=predictor, target=target)
        graph.connect("encoder", "predictor")
        graph.validate({"encoder": x, "predictor": h, "target": x})
        opt = torch.optim.Adam(graph.groups(lrs={"predictor": 1e-3}))
        graph.freeze("target")
    """

    def __init__(self, modules=None, **slots):
        super().__init__()
        self._edges = []
        self.shapes_ = {}
        if modules is not None and not hasattr(modules, "items"):
            raise TypeError("modules must be a mapping name -> nn.Module, got %s" % type(modules).__name__)
        items = list(modules.items()) if modules is not None else []
        items += list(slots.items())
        for name, module in items:
            self._add_slot(name, module)

    def _add_slot(self, name, module):
        _check_name(name)
        if name in self._modules:
            raise ValueError("duplicate slot name %r" % (name,))
        if hasattr(self, name):
            raise ValueError("slot name %r is already an attribute of the graph; pick another name" % (name,))
        if not isinstance(module, nn.Module):
            raise TypeError("slot %r must be an nn.Module, got %s" % (name, type(module).__name__))
        setattr(self, name, module)

    def _slot(self, name):
        if name not in self._modules:
            raise ValueError("unknown slot %r; slots are %s" % (name, ", ".join(map(repr, self)) or "none"))
        return self._modules[name]

    # ---- the slots ---------------------------------------------------------------
    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules)

    def __getitem__(self, name):
        return self._modules[name]

    # ---- wiring and the measured check -------------------------------------------
    def connect(self, source, target):
        """Declare that `source`'s output feeds `target`'s input, so `validate` compares the two shapes. Returns self."""
        for name in (source, target):
            self._slot(name)
        if (source, target) not in self._edges:
            self._edges.append((source, target))
        return self

    def validate(self, samples, batch_dim=0):
        """Run every slot once on its sample and check the declared connections. `samples` is {slot: tensor} or one
        tensor used for every slot. Records each slot's input and output shape and parameter count in `shapes_`,
        then compares a source's output with its target's input ignoring the batch dimension. Returns self."""
        if isinstance(samples, torch.Tensor):
            samples = {name: samples for name in self}
        if not hasattr(samples, "__getitem__"):
            raise TypeError("samples must be a tensor or a mapping slot -> tensor, got %s" % type(samples).__name__)
        for name in self:
            if name not in samples:
                raise ValueError("no sample for slot %r; validate needs a tensor for every slot" % (name,))
        self.shapes_ = {}
        with torch.no_grad(), torch.random.fork_rng():  # the dry run must not change the caller's random state
            for name in self:
                self._measure(name, samples[name])
        for source, target in self._edges:
            out, inp = self.shapes_[source]["output"], self.shapes_[target]["input"]
            if not _same_shape(out, inp, batch_dim):
                raise ValueError("connect(%r, %r): %r outputs %s but %r takes %s (batch dimension %d ignored)"
                                 % (source, target, source, out, target, inp, batch_dim))
        return self

    def _measure(self, name, sample):
        """Run one slot on `sample`, record its shapes and parameter count, and restore its training mode."""
        module = self._slot(name)
        if not isinstance(sample, torch.Tensor):
            raise ValueError("sample for slot %r must be a tensor, got %s" % (name, type(sample).__name__))
        was_training = module.training
        module.eval()
        try:
            y = module(sample)
        except Exception as e:
            raise ValueError("slot %r failed on an input of shape %s: %s" % (name, tuple(sample.shape), e)) from e
        finally:
            module.train(was_training)
        if not isinstance(y, torch.Tensor):
            raise ValueError("slot %r returned %s; validate needs a tensor output" % (name, type(y).__name__))
        self.shapes_[name] = {"input": tuple(sample.shape), "output": tuple(y.shape),
                              "params": sum(p.numel() for p in module.parameters())}

    # ---- parameters --------------------------------------------------------------
    def groups(self, lrs=None):
        """Optimizer parameter groups in slot order: one per slot with trainable parameters, carrying its "lr" when
        `lrs` ({slot: lr}) gives one. Frozen slots are left out."""
        lrs = dict(lrs or {})
        for name in lrs:
            self._slot(name)
        groups = []
        for name in self:
            params = [p for p in self[name].parameters() if p.requires_grad]
            if not params:
                continue
            group = {"params": params}
            if name in lrs:
                group["lr"] = lrs[name]
            groups.append(group)
        return groups

    def freeze(self, *names):
        """Set requires_grad=False on these slots (a target network, a fixed encoder). Returns self."""
        for name in names:
            self._slot(name).requires_grad_(False)
        return self

    def unfreeze(self, *names):
        """Set requires_grad=True again on these slots. Returns self."""
        for name in names:
            self._slot(name).requires_grad_(True)
        return self

    def trainable_parameters(self):
        """The parameters whose requires_grad is set, as a flat list."""
        return [p for p in self.parameters() if p.requires_grad]

    # ---- reporting ---------------------------------------------------------------
    def summary(self):
        """A short text table: slot, module type, parameter count, trainable count, and the measured input -> output
        shapes when `validate` ran. Returns the text."""
        rows = [("slot", "type", "params", "trainable", "input -> output")]
        for name in self:
            module = self[name]
            params = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            measured = self.shapes_.get(name)
            shapes = "%s -> %s" % (measured["input"], measured["output"]) if measured else ""
            rows.append((name, type(module).__name__, "{:,}".format(params), "{:,}".format(trainable), shapes))
        widths = [max(len(row[c]) for row in rows) for c in range(len(rows[0]))]
        lines = ["  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)).rstrip() for row in rows]
        lines.insert(1, "  ".join("-" * w for w in widths))
        return "\n".join(lines)
