import numpy as np
import torch

from rlp import config
from rlp.lab.parity import compare
from rlp.models.nets import TickAttention
from rlp.serve.live import groups, live_attention, live_mlp, research_attention, research_mlp
from rlp.train.trainer import make_model

W = int(config.world()["window"])
SV = config.lab()["serve"]


def _parity(run, model, days, research):
    out = []
    for d in days:
        ref = research(model, d, W, pad_multiple=int(SV["pad_to"]))
        out.append(compare(run.preds[d.instrument], ref, d.future, 0.15, 0.05))
    return out


def test_arrival_groups_cover_every_instrument_once() -> None:
    for t in range(50):
        g = groups(1, 0, t, 6, 6)
        assert sorted(i for grp in g for i in grp) == list(range(6))
        assert all(1 <= len(grp) <= 6 for grp in g)


def test_fixed_shape_live_path_is_bit_identical_to_the_padded_backtest(days, mlp) -> None:
    run = live_mlp(mlp, "fixed_shape", days, 7, W, int(SV["pad_to"]), int(SV["microbatch_max"]), 0, 0)
    for p in _parity(run, mlp, days, research_mlp):
        assert p.exact == p.predictions and p.flips == 0


def test_int8_weights_change_bits(days, mlp) -> None:
    run = live_mlp(mlp, "int8", days[:1], 7, W, int(SV["pad_to"]), 1, 0, 0)
    (p,) = _parity(run, mlp, days[:1], research_mlp)
    assert p.exact < p.predictions


def test_kv_cache_at_fixed_shape_matches_recomputing_the_window(days) -> None:
    torch.manual_seed(0)
    att = make_model("attention", config.lab()["train"])
    assert isinstance(att, TickAttention)
    att.eval()
    run = live_attention(att, "kv_cache_fixed", days[:2], 7, W, int(SV["pad_to"]), int(SV["microbatch_max"]), 0, 0)
    for p in _parity(run, att, days[:2], research_attention):
        assert p.exact == p.predictions


def test_live_path_predicts_every_tick_the_backtest_predicts(days, mlp) -> None:
    run = live_mlp(mlp, "microbatch", days[:1], 7, W, int(SV["pad_to"]), int(SV["microbatch_max"]), 0, 0)
    assert int(np.isnan(run.preds[0]).sum()) == W - 1
