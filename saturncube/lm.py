"""Language-model training: a causal-LM trainer with gradient accumulation, a learning-rate schedule, mixed precision,
evaluation and exact checkpoint resume, and a helper that packs token streams into fixed-length training rows.

`model.fit_lm(tokens, ...)` is available on every sequence model built with `vocab_size` (including `sc.Architecture`).
Checkpoints are written and read as plain tensors and numbers (torch.load(weights_only=True)), so resuming one cannot run code.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

CHECKPOINT_FORMAT = "saturncube.lm_checkpoint/1"
SCHEDULERS = ("cosine", "linear", "constant")


def pack_tokens(sequences, block_size, eos_id=None, drop_remainder=True, pad_id=None):
    """Concatenate token sequences into one stream (with eos_id after each, if given) and cut it into rows of block_size.
    Returns an int64 array (rows, block_size) ready for fit_lm. The last partial row is dropped, or padded with pad_id when
    drop_remainder=False (pad_id is then required)."""
    if block_size < 2:
        raise ValueError("block_size must be at least 2 (each row gives block_size - 1 training positions)")
    stream = []
    for seq in sequences:
        stream.extend(int(t) for t in seq)
        if eos_id is not None:
            stream.append(int(eos_id))
    full, rest = divmod(len(stream), block_size)
    if rest and not drop_remainder:
        if pad_id is None:
            raise ValueError("pad_id is required when drop_remainder=False")
        stream.extend([int(pad_id)] * (block_size - rest))
        full += 1
    if full == 0:
        raise ValueError("%d tokens are fewer than one block of %d" % (len(stream), block_size))
    return np.asarray(stream[:full * block_size], dtype=np.int64).reshape(full, block_size)


def evaluate_lm(model, tokens, batch_size=None):
    """Mean next-token cross-entropy (natural log) of `tokens` (rows, length) under a fitted language model.
    Perplexity is exp() of it. Used by fit_lm's validation and by sc.benchmark(task='lm')."""
    if model._module is None:
        raise RuntimeError("model is not fitted yet; call fit_lm() or load() first")
    V = model.vocab_size
    tokens = np.asarray(tokens)
    if tokens.ndim != 2 or tokens.shape[1] < 2 or not np.issubdtype(tokens.dtype, np.integer) or tokens.min() < 0 or tokens.max() >= V:
        raise ValueError("tokens must be an integer array of shape (rows, length >= 2) with ids in [0, %d)" % V)
    net, device, bsz = model._module, model.device, int(batch_size or model.batch_size)
    was_training = net.training
    net.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(tokens), bsz):
            chunk = torch.as_tensor(tokens[i:i + bsz]).long().to(device)
            logits = net(chunk[:, :-1])
            total += F.cross_entropy(logits.reshape(-1, V), chunk[:, 1:].reshape(-1), reduction="sum").item()
            count += chunk[:, 1:].numel()
    net.train(was_training)
    return total / max(count, 1)


def lr_multiplier(step, total, warmup, kind, min_ratio):
    """Learning-rate factor at optimiser step `step` (0-based): linear warmup, then cosine / linear decay to min_ratio, or constant."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    if kind == "constant" or total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    if kind == "linear":
        return 1.0 - (1.0 - min_ratio) * progress
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _amp(amp, device):
    """(dtype or None, GradScaler or None) for the amp option."""
    if amp in (False, None, "off"):
        return None, None
    if device.type not in ("cpu", "cuda"):
        raise ValueError("amp is supported on cpu (bf16) and cuda (bf16 or fp16), not on %r" % device.type)
    if amp is True:
        amp = "bf16" if device.type == "cpu" or torch.cuda.is_bf16_supported() else "fp16"
    if amp == "bf16":
        return torch.bfloat16, None
    if amp == "fp16":
        if device.type != "cuda":
            raise ValueError("amp='fp16' needs a CUDA device; use 'bf16' on the CPU")
        return torch.float16, torch.amp.GradScaler("cuda")
    raise ValueError("amp must be False, True, 'bf16' or 'fp16', got %r" % (amp,))


def train_lm(model, tokens, val_tokens=None, max_steps=None, epochs=None, batch_size=None, lr=None, weight_decay=None, warmup_steps=0,
             scheduler="cosine", min_lr_ratio=0.1, grad_accum=1, clip_grad_norm=None, amp=False, eval_every=None, log_every=None,
             checkpoint_path=None, checkpoint_every=None, resume_from=None, stop_at_step=None, seed=None, verbose=False, callbacks=None):
    """See SequenceModel.fit_lm."""
    from .base import TrainingDivergedError
    from .optim import make_optimizer

    V = model.vocab_size
    if not V:
        raise ValueError("fit_lm needs a model created with vocab_size=... (integer token ids)")
    tokens = np.asarray(tokens)
    if tokens.ndim != 2 or tokens.shape[1] < 2 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("tokens must be an integer array of shape (rows, length >= 2); pack_tokens builds one from token streams")
    if tokens.min() < 0 or tokens.max() >= V:
        raise ValueError("token ids must be in [0, %d) but the data has %d..%d" % (V, tokens.min(), tokens.max()))
    if scheduler not in SCHEDULERS:
        raise ValueError("scheduler must be one of %s" % ", ".join(map(repr, SCHEDULERS)))
    if grad_accum < 1 or warmup_steps < 0 or not 0 <= min_lr_ratio <= 1:
        raise ValueError("grad_accum must be >= 1, warmup_steps >= 0 and min_lr_ratio in [0, 1]")
    if hasattr(model, "_require_causal"):
        model._require_causal("language-model training")
    n, bsz = len(tokens), int(batch_size or model.batch_size)
    steps_per_epoch = max(1, n // (bsz * grad_accum))
    total = int(max_steps) if max_steps is not None else int((epochs or model.epochs) * steps_per_epoch)
    if total < 1:
        raise ValueError("nothing to train: max_steps must be at least 1")
    if warmup_steps >= total:
        raise ValueError("warmup_steps (%d) must be smaller than the %d training steps" % (warmup_steps, total))
    clip = clip_grad_norm if clip_grad_norm is not None else model.clip_grad_norm
    log_window = int(log_every or eval_every or max(1, total // 20))

    model.readout, model.task = "all", "classification"
    if model._declared_classes is None:
        model._declared_classes = np.arange(V)
    if model._module is None:
        # Build with the model's own readout first: a core without per-step outputs would refuse readout="all"
        # inside the network constructor, hiding which feature it cannot do. The check below names it.
        wanted = model.readout
        model.readout = "last" if wanted == "all" else wanted
        try:
            model.prepare(1, V, "classification", classes=np.arange(V))
        finally:
            model.readout = wanted
    net = model._module
    if getattr(net.core, "no_all", False):
        raise ValueError("%s cannot give an output per position, so it cannot be trained as a language model" % type(net.core).__name__)
    net.readout = "all"                    # a module built earlier (for example by prepare()) may have been given another readout
    device = model.device
    dtype, scaler = _amp(amp, torch.device(device) if not isinstance(device, torch.device) else device)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = make_optimizer(model.optimizer, params, lr if lr is not None else model.lr, weight_decay if weight_decay is not None else model.weight_decay,
                         module=net, **model.optimizer_kwargs)
    if isinstance(opt, torch.optim.LBFGS) or getattr(opt, "needs_per_sample", False):
        raise ValueError("fit_lm needs a first-order optimizer such as 'adam', 'adamw' or 'sgd', not %r" % model.optimizer)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_multiplier(s, total, warmup_steps, scheduler, min_lr_ratio))
    gen = torch.Generator().manual_seed(int(seed if seed is not None else (model.seed or 0)))
    config = {"max_steps": total, "warmup_steps": int(warmup_steps), "scheduler": scheduler, "min_lr_ratio": float(min_lr_ratio), "grad_accum": int(grad_accum),
              "batch_size": bsz, "lr": float(opt.param_groups[0]["lr"]), "amp": str(amp), "vocab_size": int(V), "model": type(model).__name__}
    hist = {"step": [], "loss": [], "lr": [], "grad_norm": [], "val_step": [], "val_loss": [], "val_ppl": []}
    step, perm, pos = 0, None, 0

    if resume_from is not None:
        ck = torch.load(resume_from, map_location="cpu", weights_only=True)
        if ck.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("%s is not a SaturnCube language-model checkpoint" % resume_from)
        diff = ["%s: checkpoint %r, now %r" % (k, ck["config"].get(k), v) for k, v in config.items() if ck["config"].get(k) != v]
        if diff:
            raise ValueError("cannot resume with different settings (the learning-rate schedule would change): " + "; ".join(diff))
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["generator"])
        torch.set_rng_state(ck["torch_rng"])
        step, perm, pos, hist = int(ck["step"]), ck["perm"], int(ck["pos"]), ck["history"]

    def save_checkpoint(path):
        torch.save({"format": CHECKPOINT_FORMAT, "config": config, "step": step, "model": net.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict() if scaler is not None else None, "generator": gen.get_state(),
                    "torch_rng": torch.get_rng_state(), "perm": perm, "pos": pos, "history": hist}, path)

    def evaluate(rows):
        net.eval()
        total_loss, count = 0.0, 0
        with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, dtype=dtype or torch.float32, enabled=dtype is not None):
            for i in range(0, len(rows), bsz):
                chunk = torch.as_tensor(rows[i:i + bsz]).long().to(device)
                logits = net(chunk[:, :-1])
                total_loss += F.cross_entropy(logits.float().reshape(-1, V), chunk[:, 1:].reshape(-1), reduction="sum").item()
                count += chunk[:, 1:].numel()
        net.train()
        return total_loss / max(count, 1)

    if val_tokens is not None:
        val_tokens = np.asarray(val_tokens)
        if val_tokens.ndim != 2 or val_tokens.shape[1] < 2 or val_tokens.min() < 0 or val_tokens.max() >= V:
            raise ValueError("val_tokens must be an integer array (rows, length >= 2) with ids in [0, %d)" % V)

    stop = total if stop_at_step is None else min(int(stop_at_step), total)
    net.train()
    callbacks = list(callbacks or [])
    for cb in callbacks:
        cb.on_train_begin(model)
    window_loss, window_gn, window_clipped, t0, seen = [], [], 0, time.perf_counter(), 0
    while step < stop:
        batches = []
        for _ in range(grad_accum):
            if perm is None or pos >= n:
                perm, pos = torch.randperm(n, generator=gen), 0
            batches.append(perm[pos:pos + bsz])
            pos += bsz
        ntok = sum(len(b) for b in batches) * (tokens.shape[1] - 1)
        step_loss = 0.0
        for idx in batches:
            chunk = torch.as_tensor(tokens[idx.numpy()]).long().to(device)
            with torch.autocast(device_type=torch.device(device).type, dtype=dtype or torch.float32, enabled=dtype is not None):
                logits = net(chunk[:, :-1])
            part = F.cross_entropy(logits.float().reshape(-1, V), chunk[:, 1:].reshape(-1), reduction="sum") / ntok
            (scaler.scale(part) if scaler is not None else part).backward()
            step_loss += part.item()
        if not math.isfinite(step_loss):
            model._diverged = {"epoch": step // steps_per_epoch, "step": step, "loss": "NaN" if math.isnan(step_loss) else "infinite",
                               "last_finite_loss": hist["loss"][-1] if hist["loss"] else float("nan")}
            for cb in callbacks:  # close a tracking run even when the run diverges
                cb.on_train_end(model)
            raise TrainingDivergedError(
                "training diverged: the loss became %s at optimiser step %d (the last finite loss was %.4g). Things to try: a smaller learning rate "
                "(lr=1e-4), a warmup (warmup_steps=...), gradient clipping (clip_grad_norm=1.0), and amp=False if you use mixed precision."
                % (model._diverged["loss"], step + 1, model._diverged["last_finite_loss"]))
        if scaler is not None:
            scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, max_norm=clip if clip is not None else float("inf")))
        hist["lr"].append(opt.param_groups[0]["lr"])
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        seen += ntok
        hist["step"].append(step)
        hist["loss"].append(step_loss)
        hist["grad_norm"].append(gnorm)
        if eval_every and val_tokens is not None and step % eval_every == 0:
            vl = evaluate(val_tokens)
            hist["val_step"].append(step)
            hist["val_loss"].append(vl)
            hist["val_ppl"].append(math.exp(min(vl, 50.0)))
            if verbose:
                print("step %d/%d  loss %.4f  val loss %.4f  perplexity %.2f  lr %.3g" % (step, total, step_loss, vl, hist["val_ppl"][-1], hist["lr"][-1]))
        elif verbose and step % log_window == 0:
            print("step %d/%d  loss %.4f  lr %.3g  grad norm %.3g" % (step, total, step_loss, hist["lr"][-1], gnorm))
        if (eval_every and val_tokens is not None and step % eval_every == 0) or step % log_window == 0:
            for cb in callbacks:
                cb.on_epoch_end(model, step, {"loss": step_loss, "lr": hist["lr"][-1], "grad_norm": gnorm})
        if checkpoint_path and checkpoint_every and step % checkpoint_every == 0:
            save_checkpoint(checkpoint_path)
    if val_tokens is not None and (not hist["val_step"] or hist["val_step"][-1] != step):
        vl = evaluate(val_tokens)
        hist["val_step"].append(step)
        hist["val_loss"].append(vl)
        hist["val_ppl"].append(math.exp(min(vl, 50.0)))
    if checkpoint_path:
        save_checkpoint(checkpoint_path)
    for cb in callbacks:
        cb.on_train_end(model)

    seconds = time.perf_counter() - t0
    hist["tokens_per_second"] = seen / seconds if seconds > 0 else float("nan")
    hist["steps_trained"], hist["max_steps"] = step, total
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        hist["peak_cuda_memory_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    model.lm_history_ = hist
    # feed the ordinary training report: one entry per logging window
    model.history_ = {"loss": [float(np.mean(hist["loss"][i:i + log_window])) for i in range(0, len(hist["loss"]), log_window)],
                      "val_loss": list(hist["val_loss"])}
    gn = np.asarray(hist["grad_norm"], dtype=float)
    windows = [gn[i:i + log_window] for i in range(0, len(gn), log_window)]
    model._grad_hist = {"mean": [float(w.mean()) for w in windows], "max": [float(w.max()) for w in windows],
                        "clipped": [int((w > clip).sum()) if clip is not None else 0 for w in windows], "steps": [len(w) for w in windows]}
    model.best_epoch_ = None
    return model
