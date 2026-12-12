import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
import torch.nn as nn

import saturncube as sc
from saturncube.architecture import StackCore, available_blocks


def motif_task(n=240, T=16, seed=0):
    """Noise sequences (n, T, 2); class 1 has a 3-step offset at a random position."""
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, T, 2)).astype(np.float32)
    y = r.integers(0, 2, n)
    for i in np.flatnonzero(y == 1):
        p = r.integers(0, T - 3)
        X[i, p:p + 3] += 2.0
    return X, y


def built(blocks, hidden=16, d_in=2, d_out=2, **kw):
    m = sc.Architecture(blocks=blocks, hidden=hidden, seed=0, **kw).prepare(d_in, d_out, "classification")
    m.module.eval()
    return m


# ------------------------------------------------------------------------------ registry ---
def test_registered_as_a_sequence_model_and_creatable_by_name():
    assert "architecture" in sc.available("sequence")
    m = sc.create("architecture", blocks=["gru"], hidden=8)
    assert isinstance(m, sc.Architecture)


def test_available_blocks_lists_core_based_models_only():
    names = available_blocks()
    assert {"gru", "mamba", "tcn", "cnn1d", "transformer_encoder", "perceiver", "s4"} <= set(names)
    assert "architecture" not in names                       # a stack cannot be a block of itself
    assert "mlp" not in names and "retrieval_augmented" not in names and "jordan" not in names


# --------------------------------------------------------------------------- block specs ---
def test_a_block_can_be_a_name_a_class_a_pair_or_a_function():
    def tiny(hidden):
        return nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())

    m = sc.Architecture(blocks=["gru", sc.TCN, ("tcn", {"n_layers": 2}), tiny], hidden=8)
    labels = [b["label"] for b in m.block_info_]
    assert labels == ["gru", "tcn", "tcn(n_layers=2)", "tiny"]


def test_unknown_block_name_suggests_the_closest_ones():
    with pytest.raises(ValueError, match=r"blocks\[1\].*unknown block 'gruu'.*did you mean.*'gru'"):
        sc.Architecture(blocks=["gru", "gruu"])


def test_a_model_that_is_not_a_core_based_block_is_refused():
    with pytest.raises(ValueError, match="'mlp' cannot be used as a block"):
        sc.Architecture(blocks=["mlp"])


def test_training_options_belong_on_the_architecture_not_on_a_block():
    with pytest.raises(ValueError, match="'lr' belongs on Architecture"):
        sc.Architecture(blocks=[("gru", {"lr": 0.1})])
    with pytest.raises(ValueError, match="'hidden' belongs on Architecture"):
        sc.Architecture(blocks=[("gru", {"hidden": 8})])


def test_module_instances_and_empty_stacks_and_tbptt_are_refused():
    with pytest.raises(TypeError, match="not a module instance"):
        sc.Architecture(blocks=[nn.Linear(4, 4)])
    with pytest.raises(ValueError, match="non-empty list"):
        sc.Architecture(blocks=[])
    with pytest.raises(ValueError, match="tbptt"):
        sc.Architecture(blocks=["gru"], tbptt=4)


def test_a_block_that_cannot_be_built_at_this_width_names_itself():
    with pytest.raises(ValueError, match=r"blocks\[0\] \(transformer_encoder\) could not be built with hidden=30"):
        sc.Architecture(blocks=["transformer_encoder"], hidden=30)


# ------------------------------------------------------------------------------ causality ---
@pytest.mark.parametrize("block,causal", [
    ("gru", True), ("tcn", True), ("mamba", True), ("s4", True), ("transformer_decoder", True),
    ("cnn1d", False), ("transformer_encoder", False), ("bigru", False), ("perceiver", False),
    (("transformer_encoder", {"causal": True}), True), (("local_attention", {"causal": True, "window": 4}), True),
])
def test_causality_is_measured_for_each_block(block, causal):
    m = sc.Architecture(blocks=[block], hidden=16)
    assert m.block_info_[0]["causal"] is causal
    assert m.causal_ is causal


def test_a_stack_is_causal_only_if_every_block_is():
    assert sc.Architecture(blocks=["tcn", "gru", "mamba"], hidden=16).causal_ is True
    m = sc.Architecture(blocks=["tcn", "cnn1d", "gru"], hidden=16)
    assert m.causal_ is False
    assert [b["causal"] for b in m.block_info_] == [True, False, True]


def test_custom_block_that_looks_ahead_is_detected():
    class Peek(nn.Module):
        def forward(self, x):                                   # every step sees the mean of the whole window
            return x + x.mean(1, keepdim=True)

    assert sc.Architecture(blocks=[lambda h: Peek()], hidden=8).causal_ is False
    assert sc.Architecture(blocks=[lambda h: nn.Linear(h, h)], hidden=8).causal_ is True


def test_next_token_training_refuses_a_stack_that_would_leak_the_answer():
    tok = np.random.default_rng(0).integers(0, 12, (40, 10))
    m = sc.Architecture(blocks=["tcn", "cnn1d"], hidden=16, vocab_size=12, epochs=2)
    with pytest.raises(ValueError, match="next-token prediction needs a causal stack.*cnn1d is not causal"):
        m.fit(tok)
    with pytest.raises(ValueError, match="generate needs a causal stack"):
        m.generate(tok[:2, :4], 2)


def test_a_causal_stack_trains_for_next_token_and_generates():
    tok = np.random.default_rng(0).integers(0, 12, (60, 10))
    m = sc.Architecture(blocks=["tcn", "gru"], hidden=16, vocab_size=12, epochs=3, seed=0).fit(tok)
    out = m.generate(tok[:2, :4], 3)
    assert out.shape == (2, 7) and (out[:, :4] == tok[:2, :4]).all()


def test_validate_false_skips_the_checks():
    tok = np.random.default_rng(0).integers(0, 12, (40, 10))
    m = sc.Architecture(blocks=["cnn1d"], hidden=16, vocab_size=12, epochs=1, validate=False)
    assert m.causal_ is None and m.block_info_ == []
    m.fit(tok)                                                  # the user asked for no checking


# ------------------------------------------------------------------------ widths and shapes ---
def test_a_wider_block_gets_a_linear_adapter_and_the_stack_runs():
    m = built(["bigru", "gru"])
    core = m.module.core
    assert isinstance(core, StackCore) and list(core.adapters.keys()) == ["0"]
    assert core.adapters["0"].in_features == 32 and core.adapters["0"].out_features == 16
    assert m.block_info_[0]["adapter"] == (32, 16) and any("Linear(32 -> 16)" in n for n in m.notes_)
    out = m.module(torch.randn(3, 10, 2))
    assert out.shape == (3, 2)


def test_adapt_false_raises_on_a_width_mismatch():
    with pytest.raises(ValueError, match=r"blocks\[0\] \(bigru\) outputs width 32 but the next block expects 16"):
        sc.Architecture(blocks=["bigru", "gru"], hidden=16, adapt=False)


def test_a_widening_last_block_needs_no_adapter():
    m = built(["gru", "bigru"])
    assert len(m.module.core.adapters) == 0 and m.module.core.out_dim == 32


def test_a_block_with_fewer_output_steps_is_reported_and_blocks_per_step_readout():
    m = sc.Architecture(blocks=["gru", "perceiver", "gru"], hidden=16)
    assert [b["out_steps"] for b in m.block_info_] == [16, 8, 16]
    assert any("blocks[1] (perceiver) outputs 8 steps" in n for n in m.notes_)
    with pytest.raises(ValueError, match="readout='all' needs one output per step, but perceiver"):
        sc.Architecture(blocks=["gru", "perceiver"], hidden=16, readout="all")
    assert built(["gru", "perceiver", "gru"]).module(torch.randn(2, 12, 2)).shape == (2, 2)


def test_a_custom_block_that_returns_the_wrong_shape_is_named():
    def flat(h):
        return nn.Sequential(nn.Flatten(), nn.Linear(16 * h, h))      # collapses the step axis

    with pytest.raises(ValueError, match=r"blocks\[0\] \(flat\) failed a dry run.*expected output of shape"):
        sc.Architecture(blocks=[flat], hidden=8)


def test_stack_applies_blocks_in_order_with_adapters_in_between():
    m = built(["bigru", "tcn", "gru"])
    core, x = m.module.core, torch.randn(2, 9, 16)
    expected = x
    for i, block in enumerate(core.blocks):
        expected = block(expected)
        if str(i) in core.adapters:
            expected = core.adapters[str(i)](expected)
    with torch.no_grad():
        assert torch.allclose(core(x), expected)


def test_readout_pooling_comes_from_the_last_block():
    m = built(["gru", "bigru"])
    y = torch.randn(2, 7, 32)
    last = m.module.core.blocks[-1]
    for mode in ("last", "mean", "max"):
        assert torch.equal(m.module.core.pool(y, mode), last.pool(y, mode))
    assert not torch.equal(m.module.core.pool(y, "last"), y[:, -1])    # a bidirectional core pools differently


# ------------------------------------------------------------------------------- reporting ---
def test_parameter_counts_in_the_report_match_the_real_blocks():
    m = built(["mamba", "gru", "bigru", "tcn"])
    for info, block in zip(m.block_info_, m.module.core.blocks):
        assert info["params"] == sum(p.numel() for p in block.parameters())


def test_summary_lists_every_block_the_adapter_and_the_total():
    m = sc.Architecture(blocks=["bigru", ("tcn", {"n_layers": 2})], hidden=16)
    text = m.summary(show=False)
    assert "bigru" in text and "tcn(n_layers=2)" in text and "Linear adapter" in text
    assert "stack causal: no" in text and "depend on the data" in text
    m.prepare(2, 2, "classification")
    assert "{:,}".format(m.n_params) in m.summary(show=False)


def test_summary_works_with_validate_false():
    text = sc.Architecture(blocks=["gru", "tcn"], hidden=8, validate=False).summary(show=False)
    assert "gru" in text and "stack causal: yes" in text


# --------------------------------------------------------------------------- determinism ---
def test_construction_does_not_consume_the_random_state():
    torch.manual_seed(123)
    before = torch.get_rng_state()
    sc.Architecture(blocks=["gru", "mamba", "transformer_encoder"], hidden=16)
    assert torch.equal(before, torch.get_rng_state())


def test_validation_does_not_change_the_initial_weights():
    a = sc.Architecture(blocks=["gru", "mamba"], hidden=16, seed=3).prepare(3, 2, "classification")
    b = sc.Architecture(blocks=["gru", "mamba"], hidden=16, seed=3, validate=False).prepare(3, 2, "classification")
    assert all(torch.equal(p, q) for p, q in zip(a.module.parameters(), b.module.parameters()))


# -------------------------------------------------------------------------------- training ---
def test_a_hybrid_learns_a_motif_task_well_above_chance():
    X, y = motif_task()
    m = sc.Architecture(blocks=[("tcn", {"n_layers": 2}), "gru"], hidden=24, epochs=30, seed=0).fit(X[:180], y[:180])
    assert m.evaluate(X[180:], y[180:])["accuracy"] > 0.85


def test_save_and_load_round_trip(tmp_path):
    X, y = motif_task(120)
    m = sc.Architecture(blocks=["tcn", "bigru", "gru"], hidden=12, epochs=4, seed=0).fit(X, y)
    path = str(tmp_path / "arch.pt")
    m.save(path)
    m2 = sc.Architecture.load(path)
    assert isinstance(m2, sc.Architecture) and m2.causal_ == m.causal_
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X), atol=1e-6)


def test_works_in_the_benchmark_next_to_its_own_parts():
    X, y = motif_task(160)
    models = {"gru": ("gru", {"hidden": 16, "epochs": 8}),
              "tcn+gru": ("architecture", {"blocks": ["tcn", "gru"], "hidden": 16, "epochs": 8})}
    res = sc.benchmark(models, X, y, seeds=1, show=False)
    assert not res.errors["gru"] and not res.errors["tcn+gru"]
    assert np.isfinite(res.scores["tcn+gru"]["log_loss"]).all()


# ------------------------------------------------------------------- tagging and saving custom blocks ---
def test_per_step_readout_trains_a_tagger_end_to_end():
    r = np.random.default_rng(0)
    X = r.normal(size=(120, 10, 2)).astype(np.float32)
    y = (X[:, :, 0] > 0).astype(int)                            # one label per step
    m = sc.Architecture(blocks=["gru", "tcn"], hidden=16, readout="all", epochs=15, seed=0).fit(X[:90], y[:90])
    assert m.predict(X[90:]).shape == (30, 10)
    assert m.evaluate(X[90:], y[90:])["accuracy"] > 0.9


def test_a_lambda_block_cannot_be_saved_and_the_message_names_it(tmp_path):
    X = np.random.default_rng(0).normal(size=(40, 8, 2)).astype(np.float32)
    y = (X[:, :, 0].mean(1) > 0).astype(int)
    m = sc.Architecture(blocks=["gru", lambda h: nn.Linear(h, h)], hidden=8, epochs=1, seed=0).fit(X, y)
    path = tmp_path / "m.pt"
    with pytest.raises(ValueError, match=r"blocks\[1\] \(<lambda>\) cannot be saved.*Nothing was written"):
        m.save(str(path))
    assert not path.exists()


def test_a_module_level_function_block_survives_save_and_a_fresh_process_load(tmp_path):
    (tmp_path / "my_blocks.py").write_text(textwrap.dedent("""
        import torch.nn as nn
        def tiny(hidden):
            return nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
    """))
    X = np.random.default_rng(0).normal(size=(40, 8, 2)).astype(np.float32)
    y = (X[:, :, 0].mean(1) > 0).astype(int)
    root = os.path.dirname(os.path.dirname(os.path.abspath(sc.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), root]))
    script = textwrap.dedent("""
        import sys, numpy as np, saturncube as sc, my_blocks
        X = np.random.default_rng(0).normal(size=(40, 8, 2)).astype(np.float32)
        y = (X[:, :, 0].mean(1) > 0).astype(int)
        if sys.argv[1] == "save":
            m = sc.Architecture(blocks=["gru", my_blocks.tiny], hidden=8, epochs=2, seed=0).fit(X, y)
            m.save(sys.argv[2]); np.save(sys.argv[2] + ".npy", m.predict_proba(X))
        else:
            m = sc.Architecture.load(sys.argv[2])
            assert np.allclose(m.predict_proba(X), np.load(sys.argv[2] + ".npy"), atol=1e-6)
            print("round trip ok")
    """)
    path = str(tmp_path / "m.pt")
    for mode in ("save", "load"):
        r = subprocess.run([sys.executable, "-c", script, mode, path], env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-800:]
    assert "round trip ok" in r.stdout


# ------------------------------------------------------------------------- named custom blocks ---
def _gated(hidden, scale=1.0):
    class Gated(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)

        def forward(self, x):
            return scale * self.a(x) * self.b(x).sigmoid()
    return Gated()


def test_register_block_makes_a_named_block_with_options_usable_in_a_stack():
    sc.register_block("test_gated", _gated, replace=True)
    assert "test_gated" in sc.available_blocks()
    m = sc.Architecture(blocks=["gru", ("test_gated", {"scale": 2.0}), "tcn"], hidden=8)
    assert [b["label"] for b in m.block_info_] == ["gru", "test_gated(scale=2.0)", "tcn"]
    built_model = m.prepare(2, 2, "classification")
    x = torch.randn(2, 6, 8)
    with torch.no_grad():
        ref = _gated(8, scale=2.0)
        ref.load_state_dict(built_model.module.core.blocks[1].state_dict())
        assert torch.allclose(built_model.module.core.blocks[1](x), ref(x))          # the option reached the factory


def test_register_block_works_as_a_decorator_and_checks_its_arguments():
    @sc.register_block("test_deco", replace=True)
    def make(hidden):
        return nn.Linear(hidden, hidden)

    assert callable(make) and "test_deco" in sc.available_blocks()
    with pytest.raises(ValueError, match="not already a registered model name"):
        sc.register_block("gru", make)
    with pytest.raises(ValueError, match="already registered; pass replace=True"):
        sc.register_block("test_deco", lambda h: nn.Linear(h, h))
    with pytest.raises(TypeError, match="must be callable"):
        sc.register_block("test_notcallable", 5)


def test_a_misspelled_custom_block_points_to_register_block():
    sc.register_block("test_gated", _gated, replace=True)
    with pytest.raises(ValueError, match=r"unknown block 'test_gatd'.*did you mean 'test_gated'.*sc\.register_block"):
        sc.Architecture(blocks=["test_gatd"])


def test_a_named_custom_block_is_saved_by_name_and_loaded_in_a_fresh_process(tmp_path):
    (tmp_path / "named_blocks.py").write_text(textwrap.dedent("""
        import torch.nn as nn
        import saturncube as sc

        @sc.register_block("scaled_lin")
        def scaled_lin(hidden, scale=1.0):
            class M(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lin = nn.Linear(hidden, hidden)
                def forward(self, x):
                    return scale * self.lin(x)
            return M()
    """))
    root = os.path.dirname(os.path.dirname(os.path.abspath(sc.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), root]))
    script = textwrap.dedent("""
        import sys, numpy as np, saturncube as sc
        X = np.random.default_rng(0).normal(size=(40, 8, 2)).astype(np.float32)
        y = (X[:, :, 0].mean(1) > 0).astype(int)
        mode, path = sys.argv[1], sys.argv[2]
        if mode == "save":
            import named_blocks
            m = sc.Architecture(blocks=["gru", ("scaled_lin", {"scale": 0.5})], hidden=8, epochs=2, seed=0).fit(X, y)
            m.save(path); np.save(path + ".npy", m.predict_proba(X))
        elif mode == "load_registered":
            import named_blocks
            m = sc.Architecture.load(path)
            assert np.allclose(m.predict_proba(X), np.load(path + ".npy"), atol=1e-6); print("round trip ok")
        else:
            try:
                sc.Architecture.load(path)
            except ValueError as e:
                print("refused:", e)
    """)
    path = str(tmp_path / "m.pt")
    outs = {}
    for mode in ("save", "load_registered", "load_unregistered"):
        r = subprocess.run([sys.executable, "-c", script, mode, path], env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-800:]
        outs[mode] = r.stdout
    assert "round trip ok" in outs["load_registered"]
    assert "unknown block 'scaled_lin'" in outs["load_unregistered"] and "register_block" in outs["load_unregistered"]


# ----------------------------------------------------------------------------- JSON configuration ---
def test_to_config_is_json_and_rebuilds_an_equal_architecture():
    import json
    m = sc.Architecture(blocks=["gru", ("tcn", {"n_layers": 2}), sc.GRU], hidden=16, readout="mean", epochs=7, seed=3)
    cfg = m.to_config()
    assert cfg["blocks"] == ["gru", ["tcn", {"n_layers": 2}], "gru"] and cfg["hidden"] == 16 and cfg["epochs"] == 7 and cfg["seed"] == 3
    again = sc.Architecture.from_config(json.loads(json.dumps(cfg)))
    assert again.to_config() == cfg
    assert [b["params"] for b in again.block_info_] == [b["params"] for b in m.block_info_] and again.causal_ == m.causal_


def test_models_rebuilt_from_one_config_start_from_identical_weights():
    cfg = sc.Architecture(blocks=["gru", "tcn"], hidden=8, seed=5).to_config()
    a = sc.Architecture.from_config(cfg).prepare(3, 2, "classification")
    b = sc.Architecture.from_config(cfg).prepare(3, 2, "classification")
    assert all(torch.equal(p, q) for p, q in zip(a.module.parameters(), b.module.parameters()))


def test_a_function_block_or_unserialisable_setting_cannot_be_written_to_a_config():
    def anon(h):
        return nn.Linear(h, h)

    with pytest.raises(ValueError, match=r"blocks\[1\] \(anon\) is a function.*sc\.register_block"):
        sc.Architecture(blocks=["gru", anon], hidden=8).to_config()
    with pytest.raises(ValueError, match="not JSON-compatible: 'optimizer_kwargs'"):
        sc.Architecture(blocks=["gru"], hidden=8, optimizer_kwargs={"x": object()}).to_config()


def test_from_config_checks_the_format_and_the_blocks_key():
    with pytest.raises(ValueError, match="unsupported config format 'other/9'"):
        sc.Architecture.from_config({"format": "other/9", "blocks": ["gru"]})
    with pytest.raises(ValueError, match="needs a 'blocks' list"):
        sc.Architecture.from_config({"hidden": 8})
