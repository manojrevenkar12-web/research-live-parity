import hashlib

import torch

from rlp import config
from rlp.train.trainer import Data, make_model, sweep, tabular, train


def _hash(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(state[k].numpy().tobytes())
    return h.hexdigest()


def test_resume_mid_epoch_gives_the_same_bits(days) -> None:
    cfg = config.lab()["train"]
    data = tabular(days[:2], int(config.world()["window"]))
    full = train(make_model("mlp", cfg, 32), data, 5, 2, 256, 0.002)
    half = train(make_model("mlp", cfg, 32), data, 5, 2, 256, 0.002, stop_after=20)
    done = train(make_model("mlp", cfg, 32), data, 5, 2, 256, 0.002, resume=half)
    assert _hash(full["model"]) == _hash(done["model"])


def test_different_seed_gives_different_weights(days) -> None:
    cfg = config.lab()["train"]
    data = tabular(days[:1], int(config.world()["window"]))
    a = train(make_model("mlp", cfg, 32), data, 1, 1, 256, 0.002)
    b = train(make_model("mlp", cfg, 32), data, 2, 1, 256, 0.002)
    assert _hash(a["model"]) != _hash(b["model"])


def test_successive_halving_spends_fewer_epochs_than_the_grid(days) -> None:
    cfg = config.lab()["train"]
    tr = tabular(days[:2], int(config.world()["window"]))
    va: Data = tabular(days[2:], int(config.world()["window"]))

    def score(m: torch.nn.Module) -> float:
        with torch.no_grad():
            return -float(torch.mean((m(va.x) - va.y) ** 2))

    r = sweep(tr, score, cfg, 3)
    assert r.epochs_halving < r.epochs_grid
    assert tuple(r.chosen) in {(float(a), int(b)) for a in cfg["sweep"]["lrs"] for b in cfg["sweep"]["hiddens"]}
