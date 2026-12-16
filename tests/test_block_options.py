import numpy as np
import pytest
import torch.nn as nn

import saturncube as sc
from saturncube.architecture import _block_options


def test_describe_block_lists_the_options_with_defaults_and_what_belongs_on_architecture():
    text = sc.describe_block("mamba", show=False)
    assert text.startswith("mamba: ") and "(registered block)" in text
    assert "n_layers" in text and "state_dim" in text and "default 8" in text
    assert "Set once on Architecture" in text and "hidden" in text
    assert "d_state" not in text


def test_describe_block_prints_unless_asked_not_to(capsys):
    sc.describe_block("tcn")
    assert "kernel_size" in capsys.readouterr().out
    sc.describe_block("tcn", show=False)
    assert capsys.readouterr().out == ""


def test_describe_block_covers_custom_blocks_and_unknown_names():
    @sc.register_block("test_described", replace=True)
    def make(hidden, scale=2.0, mode="a"):
        """A scaling block. More detail."""
        return nn.Linear(hidden, hidden)

    text = sc.describe_block("test_described", show=False)
    assert "custom block" in text and "scale" in text and "mode" in text and "A scaling block" in text
    with pytest.raises(ValueError, match="unknown block 'mambaa'.*did you mean 'mamba'"):
        sc.describe_block("mambaa", show=False)


@pytest.mark.parametrize("name", sc.available_blocks())
def test_every_block_accepts_each_option_it_advertises(name):
    """Guards against the validation rejecting an option that really works."""
    options = {k: v for k, v in _block_options(sc.base.REGISTRY[name]).items() if v is not None}
    assert sc.Architecture(blocks=[(name, options)] if options else [name], hidden=16).block_info_[0]["label"].startswith(name)
    assert sc.describe_block(name, show=False)


@pytest.mark.parametrize("given,suggestion", [
    (("mamba", {"d_state": 16}), "'state_dim'"), (("transformer_encoder", {"num_heads": 4}), "'n_heads'"),
    (("gru", {"num_layers": 2}), "'layers'"), (("tcn", {"kernel_siz": 3}), "'kernel_size'"), (("cnn1d", {"dropout_rate": 0.1}), "'dropout'"),
])
def test_an_unknown_block_option_names_the_block_and_suggests_the_intended_one(given, suggestion):
    with pytest.raises(ValueError, match=r"blocks\[0\]: unknown option '%s' for block '%s'\. Did you mean %s" % (next(iter(given[1])), given[0], suggestion)) as e:
        sc.Architecture(blocks=[given])
    assert "Valid options:" in str(e.value) and "sc.describe_block(" in str(e.value)


def test_a_known_alias_wins_over_a_loose_fuzzy_match():
    with pytest.raises(ValueError) as e:
        sc.Architecture(blocks=[("mamba", {"d_state": 16})])
    assert "Did you mean 'state_dim'?" in str(e.value) and "strategies" not in str(e.value)


def test_a_width_option_on_a_block_points_to_architecture_hidden():
    with pytest.raises(ValueError, match=r"set once on Architecture\(hidden=\.\.\.\), not per block"):
        sc.Architecture(blocks=[("tcn", {"d_model": 64})])


def test_an_option_with_no_close_name_still_lists_the_valid_ones():
    with pytest.raises(ValueError, match=r"unknown option 'zzz' for block 'cnn1d'\. Valid options: n_layers, kernel_size, dropout"):
        sc.Architecture(blocks=[("cnn1d", {"zzz": 1})])


def test_a_custom_block_with_a_fixed_signature_is_checked_and_one_with_kwargs_is_not():
    @sc.register_block("test_fixed", replace=True)
    def fixed(hidden, scale=1.0):
        return nn.Linear(hidden, hidden)

    @sc.register_block("test_free", replace=True)
    def free(hidden, **options):
        return nn.Linear(hidden, hidden)

    with pytest.raises(ValueError, match=r"unknown option 'scal' for block 'test_fixed'\. Did you mean 'scale'"):
        sc.Architecture(blocks=[("test_fixed", {"scal": 2.0})])
    assert sc.Architecture(blocks=[("test_free", {"anything": 1})], hidden=8).block_info_


@pytest.mark.parametrize("call", [lambda: sc.create("mamba", d_state=16), lambda: sc.create("mlp", learning_rate=0.1), lambda: sc.create("gru", hiddn=8)])
def test_create_reports_unknown_options_the_same_helpful_way(call):
    with pytest.raises(ValueError, match=r"unknown option '\w+'\. Did you mean .*Options of this model: .*Options every model accepts: .*lr") as e:
        call()
    assert "BaseModel.__init__" not in str(e.value)


def test_create_suggests_lr_for_learning_rate_and_keeps_other_type_errors():
    with pytest.raises(ValueError, match="Did you mean 'lr'"):
        sc.create("mlp", learning_rate=0.1)
    with pytest.raises(TypeError, match="positional"):
        sc.create("mlp", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)


def test_a_benchmark_shows_the_helpful_message_for_a_model_with_a_wrong_option():
    X, y = np.random.default_rng(0).normal(size=(40, 6, 2)).astype("float32"), np.arange(40) % 2
    res = sc.benchmark({"m": ("mamba", {"d_state": 16}), "g": "gru"}, X, y, seeds=1, show=False, epochs=1)
    assert res.errors["m"] and "Did you mean 'state_dim'" in str(res.errors["m"])
    assert not res.errors["g"]


def test_a_name_from_another_library_is_suggested_even_when_it_looks_nothing_like_ours():
    """'depth' is not close to 'n_layers' by spelling: only the alias table can suggest it."""
    with pytest.raises(ValueError, match=r"unknown option 'depth' for block 'tcn'\. Did you mean 'n_layers'\?"):
        sc.Architecture(blocks=[("tcn", {"depth": 4})])
    with pytest.raises(ValueError, match=r"unknown option 'num_epochs'\. Did you mean 'epochs'\?"):
        sc.create("mlp", num_epochs=3)
