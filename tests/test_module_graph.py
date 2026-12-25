import pytest
import torch
import torch.nn as nn

from saturncube.module_graph import ModuleGraph


# ------------------------------------------------------------------------------ slots ---
def test_slots_are_real_submodules_by_attribute_and_by_item():
    enc, hd = nn.Linear(4, 8), nn.Linear(8, 2)
    graph = ModuleGraph({"encoder": enc}, head=hd)
    assert graph.encoder is enc
    assert graph["head"] is hd
    assert set(graph.state_dict()) == {"encoder.weight", "encoder.bias", "head.weight", "head.bias"}
    graph.eval()
    assert not enc.training and not hd.training              # eval() reaches the slots
    graph.train()
    assert enc.training and hd.training


def test_len_and_iteration_follow_insertion_order():
    graph = ModuleGraph({"b": nn.Linear(2, 2), "a": nn.Linear(2, 2)}, c=nn.Linear(2, 2))
    assert len(graph) == 3
    assert list(graph) == ["b", "a", "c"]


def test_a_duplicate_or_invalid_name_raises():
    m = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="duplicate"):
        ModuleGraph({"a": m}, a=m)
    with pytest.raises(ValueError, match="identifier"):
        ModuleGraph({"not a name": m})
    with pytest.raises(ValueError, match="attribute"):
        ModuleGraph(forward=m)


def test_parameters_include_every_slot():
    graph = ModuleGraph(a=nn.Linear(3, 4), b=nn.Linear(4, 5))
    total = sum(p.numel() for p in graph.parameters())
    assert total == (3 * 4 + 4) + (4 * 5 + 5)


# --------------------------------------------------------------------------- validate ---
def test_validate_records_shapes_and_parameter_counts_for_every_slot():
    graph = ModuleGraph(encoder=nn.Linear(4, 8), head=nn.Linear(8, 2))
    assert graph.validate({"encoder": torch.randn(3, 4), "head": torch.randn(3, 8)}) is graph
    assert graph.shapes_["encoder"] == {"input": (3, 4), "output": (3, 8), "params": 4 * 8 + 8}
    assert graph.shapes_["head"] == {"input": (3, 8), "output": (3, 2), "params": 8 * 2 + 2}


def test_one_tensor_is_used_for_every_slot():
    graph = ModuleGraph(a=nn.Linear(4, 4), b=nn.Linear(4, 4))
    graph.validate(torch.randn(2, 4))
    assert graph.shapes_["a"]["input"] == (2, 4) and graph.shapes_["b"]["input"] == (2, 4)


def test_a_missing_sample_names_the_slot():
    graph = ModuleGraph(encoder=nn.Linear(4, 8), head=nn.Linear(8, 2))
    with pytest.raises(ValueError, match="'head'"):
        graph.validate({"encoder": torch.randn(3, 4)})


def test_a_wrong_sample_shape_names_the_slot():
    graph = ModuleGraph(encoder=nn.Linear(4, 8))
    with pytest.raises(ValueError, match="'encoder'"):
        graph.validate({"encoder": torch.randn(3, 5)})


def test_validate_restores_the_training_mode_and_the_random_state():
    class Noisy(nn.Module):
        def forward(self, x):
            return x + torch.randn_like(x)

    graph = ModuleGraph(noisy=Noisy())
    graph.train()
    sample = torch.randn(2, 3)
    before = torch.random.get_rng_state()
    graph.validate({"noisy": sample})
    assert graph.noisy.training
    assert torch.equal(before, torch.random.get_rng_state())


# ---------------------------------------------------------------------------- connect ---
def test_connect_and_validate_accept_a_matching_pair_with_any_batch_size():
    graph = ModuleGraph(encoder=nn.Linear(4, 8), head=nn.Linear(8, 2))
    assert graph.connect("encoder", "head") is graph
    graph.validate({"encoder": torch.randn(2, 4), "head": torch.randn(5, 8)})   # the batch may differ
    graph.connect("encoder", "head")                                          # a repeated call is a no-op
    assert len(graph._edges) == 1


def test_connect_and_validate_catch_a_shape_mismatch_naming_both_slots():
    graph = ModuleGraph(encoder=nn.Linear(4, 8), head=nn.Linear(16, 2))
    graph.connect("encoder", "head")
    with pytest.raises(ValueError, match=r"'encoder'.*\(2, 8\).*'head'.*\(2, 16\)"):
        graph.validate({"encoder": torch.randn(2, 4), "head": torch.randn(2, 16)})


def test_batch_dim_picks_which_dimension_may_differ():
    graph = ModuleGraph(a=nn.Identity(), b=nn.Identity())
    graph.connect("a", "b")
    graph.validate({"a": torch.randn(2, 3, 5), "b": torch.randn(2, 7, 5)}, batch_dim=1)
    with pytest.raises(ValueError, match="connect"):
        graph.validate({"a": torch.randn(2, 3, 5), "b": torch.randn(2, 7, 6)}, batch_dim=1)


def test_connect_names_an_unknown_slot():
    with pytest.raises(ValueError, match="'nope'"):
        ModuleGraph(a=nn.Linear(2, 2)).connect("a", "nope")


# ----------------------------------------------------------------------------- freeze ---
def test_freeze_excludes_a_slot_from_groups_and_trainable_parameters():
    graph = ModuleGraph(encoder=nn.Linear(4, 8), head=nn.Linear(8, 2))
    all_trainable = sum(p.numel() for p in graph.trainable_parameters())
    assert len(graph.groups()) == 2
    assert graph.freeze("encoder") is graph
    assert not any(p.requires_grad for p in graph.encoder.parameters())
    assert sum(p.numel() for p in graph.trainable_parameters()) == 8 * 2 + 2
    frozen_ids = {id(q) for q in graph.encoder.parameters()}
    groups = graph.groups()
    assert len(groups) == 1
    assert all(id(p) not in frozen_ids for group in groups for p in group["params"])
    assert graph.unfreeze("encoder") is graph
    assert all(p.requires_grad for p in graph.encoder.parameters())
    assert sum(p.numel() for p in graph.trainable_parameters()) == all_trainable
    assert len(graph.groups()) == 2


def test_freeze_names_an_unknown_slot():
    with pytest.raises(ValueError, match="'nope'"):
        ModuleGraph(a=nn.Linear(2, 2)).freeze("nope")
    with pytest.raises(ValueError, match="'nope'"):
        ModuleGraph(a=nn.Linear(2, 2)).unfreeze("nope")


# ----------------------------------------------------------------------------- groups ---
def test_groups_put_the_lr_overrides_on_their_slots():
    enc, hd = nn.Linear(2, 3), nn.Linear(3, 1)
    graph = ModuleGraph(encoder=enc, head=hd)
    groups = graph.groups(lrs={"head": 1e-3})
    assert len(groups) == 2
    by_param = {id(p): group for group in groups for p in group["params"]}
    assert by_param[id(hd.weight)]["lr"] == 1e-3
    assert "lr" not in by_param[id(enc.weight)]
    with pytest.raises(ValueError, match="'nope'"):
        graph.groups(lrs={"nope": 0.1})


# ---------------------------------------------------------------------------- summary ---
def test_summary_mentions_every_slot_and_the_measured_shapes():
    graph = ModuleGraph(encoder=nn.Linear(4, 8), head=nn.Linear(8, 2))
    text = graph.summary()
    assert "encoder" in text and "head" in text and "Linear" in text
    graph.validate({"encoder": torch.randn(2, 4), "head": torch.randn(2, 8)})
    assert "(2, 4) -> (2, 8)" in graph.summary()
