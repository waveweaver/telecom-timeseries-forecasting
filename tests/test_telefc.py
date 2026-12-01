import numpy as np
import pandas as pd
import pytest

from telefc.data import COVARIATES, TARGETS, Recording, naive_scale
from telefc.metrics import QUANTILES, coverage80, mase, pinball, wql_parts
from telefc.models import MovingMean, Naive, RidgeAR
from telefc.windows import SETTINGS, make_windows, training_pairs


def fake_recording(n=3000, seed=0, name="normal/stationary/Zone_A/congestion/File"):
    rng = np.random.default_rng(seed)
    cols = {c: rng.gamma(2.0, 100.0, n) for c in TARGETS + COVARIATES}
    cols["TX_Bytes"][rng.random(n) < 0.5] = 0.0  # zero-inflated, like the real KPI
    return Recording(name, pd.DataFrame(cols), 1.0)


def test_naive_scale_hand_value_and_floor():
    assert naive_scale(np.array([1.0, 3.0, 2.0])) == pytest.approx(1.5)
    assert naive_scale(np.array([5.0, 5.0, 5.0])) == 1.0  # constant series: no division by 0


def test_pinball_and_wql_hand_values():
    y = np.array([10.0])
    assert pinball(y, np.array([8.0]), 0.9)[0] == pytest.approx(1.8)
    assert pinball(y, np.array([12.0]), 0.9)[0] == pytest.approx(0.2)
    perfect = np.repeat(y[None, :], len(QUANTILES), axis=0)
    num, den = wql_parts(y, perfect)
    assert num == 0.0 and den == 10.0
    assert mase(np.array([2.0, 4.0]), np.array([3.0, 3.0]), 0.5) == pytest.approx(2.0)


def test_coverage80_counts_points_inside_q10_q90():
    q = np.zeros((9, 4))
    q[0], q[-1] = 0.0, 1.0
    assert coverage80(np.array([0.5, 2.0, -1.0, 1.0]), q) == pytest.approx(0.5)


@pytest.mark.parametrize("res", ["1s", "100ms"])
def test_windows_respect_the_time_split(res):
    rec = fake_recording(n=6000)
    C, H = SETTINGS[res]
    tr_end, va_end = rec.bounds()
    test = make_windows([rec], TARGETS, COVARIATES, res, "test")
    val = make_windows([rec], TARGETS, COVARIATES, res, "val")
    assert all(w.origin >= va_end and w.origin + H <= rec.n for w in test)
    assert all(tr_end <= w.origin and w.origin + H <= va_end + H for w in val)
    w = test[0]
    y = rec.frame[w.target].to_numpy()
    assert np.array_equal(w.context, y[w.origin - C:w.origin])
    assert np.array_equal(w.future, y[w.origin:w.origin + H])
    assert w.target not in w.covariates


def test_training_pairs_come_only_from_the_training_part():
    rec = fake_recording(n=2000)
    tr_end, _ = rec.bounds()
    rec.frame.loc[tr_end:, "TX_Bytes"] = -999.0  # poison everything after training
    x, y = training_pairs([rec], "TX_Bytes", "1s", p=16, stride=1, max_pairs=10_000)
    assert (x != -999.0).all() and (y != -999.0).all()


def test_point_models_and_calibrated_quantiles_are_ordered():
    recs = [fake_recording(seed=s, name=f"normal/mobile/App{s}") for s in range(3)]
    val = make_windows(recs, TARGETS, COVARIATES, "1s", "val")
    test = make_windows(recs, TARGETS, COVARIATES, "1s", "test")
    for model in (Naive(), MovingMean(), RidgeAR(p=16)):
        model.fit(recs, "1s", val)
        q = model.predict(test)
        assert q.shape == (len(test), 9, SETTINGS["1s"][1])
        assert np.all(np.diff(q, axis=1) >= -1e-9)  # quantiles non-decreasing
        assert np.isfinite(q).all()


def test_ridge_scale_floor_keeps_near_zero_contexts_finite():
    recs = [fake_recording(seed=1)]
    val = make_windows(recs, ["TX_Bytes"], [], "1s", "val")
    m = RidgeAR(p=16)
    m.fit(recs, "1s", val)
    w = val[0]
    w.context = np.zeros_like(w.context)
    w.context[-1] = 1e-9
    assert np.isfinite(m.point([w])).all()
    assert np.abs(m.point([w])).max() < 1e4
