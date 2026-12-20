"""The Hugging Face integration: fully offline with a tiny local model, plus clear dependency errors."""
import os
import sys

import numpy as np
import pytest

import saturncube as sc
from saturncube.integrations import huggingface as hfmod

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

TEXTS = ["good movie", "bad movie", "good book", "bad book"] * 8
LABELS = [1, 0, 1, 0] * 8


def test_loading_from_a_local_directory_infers_and_predicts(tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    assert m.task == "sequence-classification" and m.module is not None and m.tokenizer is not None
    assert m.config.num_labels == 2 and list(m.classes_) == ["neg", "pos"] and m.n_params > 0
    p = m.predict_proba(["good movie", "bad movie"])
    assert p.shape == (2, 2) and np.allclose(p.sum(1), 1, atol=1e-6)
    assert set(m.predict(TEXTS)) <= {"neg", "pos"}
    ev = m.evaluate(TEXTS, LABELS)
    assert set(ev) == {"accuracy", "loss"} and 0 <= ev["accuracy"] <= 1
    assert "sequence-classification" in repr(m)


def test_fine_tuning_then_save_and_reload(tmp_path, tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    before = m.evaluate(TEXTS, LABELS)["loss"]
    m.fit(TEXTS, LABELS, epochs=4, batch_size=8, lr=1e-3, seed=0, val_data=(TEXTS, LABELS))
    after = m.evaluate(TEXTS, LABELS)
    assert after["accuracy"] > 0.8 and after["loss"] <= before
    assert m.history_["loss"] and m.history_["val_loss"]
    out = str(tmp_path / "saved")
    m.save(out)
    assert os.path.isfile(os.path.join(out, "config.json")) and os.path.isfile(os.path.join(out, "saturncube_hf.json"))
    back = hfmod.HFModel.load(out)
    assert back.task == "sequence-classification"
    assert np.allclose(back.predict_proba(TEXTS), m.predict_proba(TEXTS), atol=1e-5)


def test_fit_truncates_training_and_validation_texts_at_max_length(tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    m.fit(TEXTS, LABELS, epochs=1, batch_size=8, max_length=1, val_data=(TEXTS, LABELS))
    assert [m.trainer_.train_dataset[i]["input_ids"].shape[0] for i in range(len(m.trainer_.train_dataset))] == [1] * len(TEXTS)
    assert [m.trainer_.eval_dataset[i]["input_ids"].shape[0] for i in range(len(m.trainer_.eval_dataset))] == [1] * len(TEXTS)


def test_labels_by_name_follow_id2label_and_also_work_in_fit(tiny_model_dir):
    m = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    m.model.config.id2label = {0: "pos", 1: "neg"}  # deliberately not sorted: a binary search would be wrong
    names = ["neg", "pos", "neg", "pos"] * 8
    assert (m._label_indices(names) == LABELS).all()
    assert m.evaluate(TEXTS, names) == m.evaluate(TEXTS, LABELS)
    m.fit(TEXTS, names, epochs=1, batch_size=8)     # fit maps names too
    with pytest.raises(ValueError, match="not in the model's classes"):
        m._label_indices(["neutral"] * 2)


def test_fit_refuses_language_model_tasks(tiny_model_dir):
    base = sc.hf.from_pretrained(tiny_model_dir, local_files_only=True)
    for task in ("causal-lm", "masked-lm"):
        lm = hfmod.HFModel(base.module, base.tokenizer, task=task)
        with pytest.raises(ValueError, match="sequence-classification"):
            lm.fit(TEXTS, LABELS)


def test_a_missing_transformers_gives_an_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"saturncube\[huggingface\]"):
        hfmod.from_pretrained("anything")


def test_unknown_task_and_a_missing_directory_are_clear(tmp_path):
    with pytest.raises(ValueError, match="task must be"):
        hfmod.from_pretrained("x", task="translation")
    with pytest.raises(OSError, match="could not be loaded"):
        hfmod.from_pretrained(str(tmp_path / "missing"), local_files_only=True)


@pytest.mark.skipif(not os.environ.get("SATURNCUBE_HF_HUB_TEST"), reason="hits the network: set SATURNCUBE_HF_HUB_TEST=1")
def test_loading_from_the_hugging_face_hub():
    m = sc.hf.from_pretrained("hf-internal-testing/tiny-random-bert")
    assert m.module is not None and m.tokenizer is not None and m.predict_proba(["hi"]).shape == (1, 2)
