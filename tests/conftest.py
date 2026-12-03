from __future__ import annotations

import pytest
import torch

from rlp import config
from rlp.market.world import Day, simulate_day
from rlp.train.trainer import make_model, tabular, train


@pytest.fixture(scope="session")
def days() -> list[Day]:
    return [simulate_day(7, "dev", i, 0) for i in range(3)]


@pytest.fixture(scope="session")
def mlp(days: list[Day]) -> torch.nn.Module:
    torch.set_num_threads(1)
    m = make_model("mlp", config.lab()["train"], hidden=32)
    train(m, tabular(days, int(config.world()["window"])), seed=7, epochs=1, batch=256, lr=0.002)
    return m.eval()
