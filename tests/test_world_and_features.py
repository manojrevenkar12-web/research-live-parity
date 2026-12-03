import numpy as np

from rlp import config
from rlp.features import IncrementalFeatures, LiveFeatures, day_features
from rlp.market.world import simulate_day

W = int(config.world()["window"])


def test_same_seed_same_day_and_splits_differ() -> None:
    a, b = simulate_day(3, "dev", 1, 2), simulate_day(3, "dev", 1, 2)
    assert np.array_equal(a.raw, b.raw) and np.array_equal(a.future, b.future)
    assert not np.array_equal(a.raw, simulate_day(3, "heldout", 1, 2).raw)


def test_live_ring_buffer_is_bit_identical_to_the_backtest(days) -> None:
    d = days[0]
    ref = day_features(d.raw, W)
    live = LiveFeatures(W)
    rows = [f for t in range(d.raw.shape[0]) if (f := live.push(d.raw[t])) is not None]
    assert np.array_equal(np.stack(rows), ref)


def test_incremental_features_are_close_but_not_identical(days) -> None:
    d = days[0]
    ref = day_features(d.raw, W)
    inc = IncrementalFeatures(W)
    rows = np.stack([f for t in range(d.raw.shape[0]) if (f := inc.push(d.raw[t])) is not None])
    assert rows.shape == ref.shape
    assert np.allclose(rows, ref, atol=1e-3)
    assert not np.array_equal(rows, ref)
