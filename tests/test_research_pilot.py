"""The VisionLab JEPA pattern in SaturnCube pieces: ModuleGraph + EMA + Trainer, on synthetic images.

It mirrors the notebook's structure (an encoder, a frozen EMA target, a predictor and a detection head,
trained with a custom mask loss and two learning rates) without the dataset: the question here is whether
the abstractions carry the research code, not whether JEPA learns.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

import saturncube as sc


class Encoder(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, width, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, stride=2, padding=1))

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(width + 1, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, width, 1))

    def forward(self, features_and_mask):             # the notebook concatenates the features and the mask
        return self.net(features_and_mask)


def test_the_jepa_research_loop_runs_on_trainer_and_module_graph():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 16, 16)
    encoder = Encoder()
    parts = sc.ModuleGraph(encoder=encoder, target=copy.deepcopy(encoder), predictor=Predictor(8),
                           head=nn.Conv2d(8, 5, 1))
    parts.freeze("target")
    parts.connect("encoder", "head")
    parts.validate({"encoder": x, "target": x, "predictor": torch.randn(4, 9, 4, 4), "head": torch.randn(4, 8, 4, 4)})
    assert parts.shapes_["encoder"]["output"] == (4, 8, 4, 4)

    optimizer = torch.optim.AdamW(parts.groups(lrs={"head": 1e-2}))
    trainer = sc.Trainer(parts, optimizer=optimizer, clip_grad_norm=5.0,
                         ema=sc.EMA(parts.encoder, parts.target, decay=0.9))

    def step(batch):
        h = parts.encoder(batch)
        with torch.no_grad():
            t = parts.target(batch)
        mask = torch.zeros(batch.shape[0], 1, 4, 4)
        mask[:, :, 1:3, 1:3] = 1
        p = parts.predictor(torch.cat([h, mask], dim=1))
        loss = F.smooth_l1_loss(p * mask, t * mask)
        obj = parts.head(h)[:, :1].sigmoid().mean()
        return {"loss": loss + 0.1 * obj, "obj": obj}

    target_before = [p.clone() for p in parts.target.parameters()]
    target_ids = {id(p) for p in parts.target.parameters()}
    assert not any(id(p) in target_ids for p in parts.trainable_parameters())  # frozen: the optimizer never sees it
    trainer.fit([x] * 3, step, epochs=3, val_batches=[x], verbose=False)
    assert len(trainer.history_["loss"]) == 3 and {"loss", "obj", "val_loss", "val_obj"} <= set(trainer.history_)
    report = trainer.training_report()
    assert report["status"] == "ok" and report["epochs_run"] == 3 and report["grad_norm"]["steps"] == 9

    assert all(not p.requires_grad for p in parts.target.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(target_before, parts.target.parameters()))  # EMA moved it
    assert optimizer.param_groups[0]["lr"] == 1e-2 or any(g.get("lr") == 1e-2 for g in optimizer.param_groups)
