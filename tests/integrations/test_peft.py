"""LoRA through PEFT on the tiny local model: only the adapter trains, and it saves, reloads and merges."""
import os
import sys

import numpy as np
import pytest

import saturncube as sc
from saturncube.integrations import huggingface as hfmod

pytest.importorskip("transformers")
pytest.importorskip("accelerate")
peft = pytest.importorskip("peft")

TEXTS = ["good movie", "bad movie", "good book", "bad book"] * 8
LABELS = [1, 0, 1, 0] * 8


def _trained(tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True).apply_lora(r=4, alpha=8)
    m.fit(TEXTS, LABELS, epochs=4, batch_size=8, lr=1e-3, seed=0)
    return m


def test_lora_makes_only_the_adapter_trainable(tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    before = m.n_params
    assert m.peft_config is None and m.n_trainable_params == before  # a plain model trains everything
    m.apply_lora(r=4, alpha=8)
    assert m.peft_config["default"].r == 4 and m.peft_config["default"].lora_alpha == 8
    assert m.n_params > before and 0 < m.n_trainable_params < 0.25 * m.n_params
    assert "trainable=" in repr(m)

    import torch
    frozen = {n: p.detach().clone() for n, p in m.module.named_parameters() if not p.requires_grad}
    trainable = {n: p.detach().clone() for n, p in m.module.named_parameters() if p.requires_grad}
    m.fit(TEXTS, LABELS, epochs=2, batch_size=8, lr=1e-3, seed=0)
    after = dict(m.module.named_parameters())
    assert frozen and all(torch.equal(t, after[n]) for n, t in frozen.items())      # the base weights are frozen
    assert any(not torch.equal(t, after[n]) for n, t in trainable.items())          # the adapter did learn


def test_lora_fine_tuning_saves_and_reloads(tmp_path, tiny_model_dir):
    m = _trained(tiny_model_dir)
    assert m.evaluate(TEXTS, LABELS)["accuracy"] > 0.8
    wanted = m.predict_proba(TEXTS)
    out = str(tmp_path / "lora")
    m.save(out)
    assert os.path.isdir(os.path.join(out, "adapter"))  # the small adapter sits next to the base weights
    assert not os.path.exists(os.path.join(out, "adapter_config.json"))  # the root stays a plain base model
    back = hfmod.HFModel.load(out)
    assert back.peft_config is not None and back.n_trainable_params == 0  # inference by default
    assert np.allclose(back.predict_proba(TEXTS), wanted, atol=1e-5)
    again = hfmod.HFModel.load(out, trainable=True)
    assert again.n_trainable_params == m.n_trainable_params


def test_merge_lora_keeps_the_predictions_and_drops_the_adapter(tiny_model_dir):
    m = _trained(tiny_model_dir)
    wanted = m.predict_proba(TEXTS)
    m.merge_lora()
    assert m.peft_config is None and not isinstance(m.module, peft.PeftModel)
    assert np.allclose(m.predict_proba(TEXTS), wanted, atol=1e-5)


def test_lora_errors_are_clear(tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    with pytest.raises(ValueError, match="merge_lora needs an adapter"):
        m.merge_lora()
    m.apply_lora()
    with pytest.raises(ValueError, match="already applied"):
        m.apply_lora()


def test_a_missing_peft_gives_an_install_hint(monkeypatch, tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    monkeypatch.setitem(sys.modules, "peft", None)
    with pytest.raises(ImportError, match=r"saturncube\[peft\]"):
        m.apply_lora()
