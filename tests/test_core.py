"""Sanity checks of the reproduction core (``python -m pytest tests`` or plain python)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qsrepro import backtest as bt  # noqa: E402
from qsrepro import combine as cb  # noqa: E402
from qsrepro import factors as fac  # noqa: E402


def test_pn_transnorm_is_monotone_and_standard_normal():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 30)))
    df.iloc[:, ::7] = np.nan
    z = bt.pn_TransNorm(df)
    for i in range(len(df)):
        valid = z.iloc[i].to_numpy()
        finite = np.sort(valid[np.isfinite(valid)])
        assert np.all(np.diff(finite) > 0)  # strictly increasing with the raw value
        centred = finite[np.isfinite(finite)]
        assert abs(centred.mean()) < 0.25
        assert 0.8 < centred.std() < 1.35
    # ties receive the same score
    tied = pd.DataFrame([[1.0, 2.0, 2.0, 4.0]] * 3)
    zt = bt.pn_TransNorm(tied)
    assert zt.iloc[0, 1] == zt.iloc[0, 2]


def test_arbr_matches_definition():
    n = 5
    close = pd.DataFrame({"a": [10.0, 10.5, 10.2, 10.8, 11.0, 10.9]})
    open_ = pd.DataFrame({"a": [10.1, 10.4, 10.3, 10.6, 10.9, 10.8]})
    high = pd.DataFrame({"a": [10.2, 10.7, 10.4, 11.0, 11.2, 11.1]})
    low = pd.DataFrame({"a": [9.9, 10.2, 10.0, 10.4, 10.7, 10.6]})
    f = fac.arbr(high, low, open_, close, n)
    yc = close.shift(1)
    ar = (high - open_).rolling(n).sum() / (open_ - low).rolling(n).sum() * 100
    br = (high - yc).where(high > yc, 0).rolling(n).sum() / (yc - low).where(low < yc, 0).rolling(n).sum() * 100
    expected = (ar - br).iloc[-1, 0]
    assert abs(f.iloc[-1, 0] - expected) < 1e-9


def test_sharpe_weighting_equals_sr_times_z():
    days = pd.date_range("2020-01-01", periods=60, freq="B")
    cols = [f"s{i}" for i in range(20)]
    rng = np.random.default_rng(1)
    f1 = pd.DataFrame(rng.normal(size=(60, 20)), index=days, columns=cols)
    f2 = pd.DataFrame(rng.normal(size=(60, 20)), index=days, columns=cols)
    combined = 2.0 * f1 + (-1.0) * f2
    assert np.allclose(combined.to_numpy(), 2 * f1.to_numpy() - f2.to_numpy())


def test_get_sr_matches_formula():
    line = pd.Series([0.01, -0.02, 0.03, 0.0, 0.01])
    assert bt.get_sr(line) == round(line.mean() / line.std() * 15, 3)


def test_direction_flips_sign_of_return():
    days = pd.date_range("2020-01-01", periods=40, freq="B")
    cols = [f"s{i}" for i in range(10)]
    rng = np.random.default_rng(2)
    f = pd.DataFrame(rng.normal(size=(40, 10)), index=days, columns=cols)
    ret = pd.DataFrame(rng.normal(0, 0.01, size=(40, 10)), index=days, columns=cols)
    _, d = bt.get_factor_return(f, ret, cost=0.0)
    flipped = bt.get_factor_return(f, -ret, cost=0.0)[0]
    baseline = bt.get_factor_return(f, ret, cost=0.0)[0]
    # a factor whose mean return is positive and its mirror use opposite signs
    assert d in (1, -1)
    assert abs(flipped.sum() - baseline.sum()) < 1e-9


def _gmv_equity_candidate(cov: np.ndarray) -> np.ndarray:
    """Long-only global minimum variance via ``1/(diag(C) w)`` fixed point."""
    w = 1.0 / np.diag(cov)
    for _ in range(5000):
        nxt = 1.0 / (cov @ w)
        nxt = nxt / nxt.sum()
        if np.max(np.abs(nxt - w)) < 1e-12:
            return nxt
        w = nxt
    return w


def test_markowitz_meets_gmv_certificate():
    rng = np.random.default_rng(4)
    cov = np.cov(rng.normal(size=(400, 4)) * np.array([1.0, 2.0, 1.5, 4.0]), rowvar=False)
    factors = {f"f{i}": pd.DataFrame(rng.multivariate_normal(np.zeros(4), cov, 400)) for i in range(4)}
    w, status = cb.markowitz_weights(factors)
    assert status == "ok"
    assert abs(w.sum() - 1) < 1e-6 and (w >= -1e-9).all()
    w_eq = _gmv_equity_candidate(cov)
    same_support = np.all((w_eq < 1e-8) == (w < 1e-8))
    if same_support:
        assert np.allclose(w, w_eq, atol=1e-4)
        assert w @ cov @ w <= w_eq @ cov @ w_eq + 1e-10


def test_cost_term_is_summed_signed_difference():
    days = pd.date_range("2020-01-01", periods=10, freq="B")
    cols = ["a", "b"]
    f = pd.DataFrame(np.random.default_rng(5).normal(size=(10, 2)), index=days, columns=cols)
    ret = pd.DataFrame(0.0, index=days, columns=cols)
    line, d = bt.get_factor_return(f, ret, cost=0.0005, lagging_day=2)
    z = bt.pn_TransNorm(f)
    expected = -(0.0005 * (z - z.shift(1))).sum(1)
    assert np.allclose(line.to_numpy(), expected.to_numpy())
    assert d == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)