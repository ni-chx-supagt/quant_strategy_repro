"""§4 多因子组合与回测 — Sharpe-weighted and Markowitz factor combination.

Transcribed from the source notebook:

* 夏普率加权 (Sharpe weighting): ``combined = sum(SR_i * z_i)`` where ``SR_i``
  is the *in-sample* Sharpe ratio of factor ``i`` and ``z_i`` its normalized
  daily value; run on the out-of-sample window.
* 马科维茨方法 (Markowitz): the weights minimize portfolio variance under
  ``sum(w) = 1``, ``0 <= w <= 1`` (no return target, i.e. the long-only global
  minimum-variance portfolio), fitted on the in-sample *daily factor values*
  (each factor resampled to one column) and then applied to the out-of-sample
  window.

Both combinations are prepared on the 8 high-frequency factors of §2 by the
source; this reproduction supplies the 4 low-frequency factors of §3 instead,
so the combinations here run on ``[hf, lf]`` or ``[lf]`` only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def sharpe_weights(sr_by_factor: dict[str, float]) -> dict[str, float]:
    return dict(sr_by_factor)


def combine_sharpe(factors: dict[str, pd.DataFrame], srs: dict[str, float]) -> pd.DataFrame:
    combined = None
    for name, panel in factors.items():
        sr = srs[name]
        term = sr * panel
        combined = term if combined is None else combined + term
    if combined is None:
        raise ValueError("no factor to combine")
    return combined


def markowitz_weights(factors: dict[str, pd.DataFrame]) -> tuple[np.ndarray, str]:
    """Long-only minimum-variance weights over the daily factor values.

    Mirrors the source: the objective is ``w' Cov w`` with ``Cov`` the sample
    covariance (not annualized) of the daily factor values, subject to
    ``0 <= w <= 1`` and ``sum(w) = 1``, starting from equal weights.
    """
    columns = [panel.mean(axis=1) for panel in factors.values()]
    returns_df = pd.concat(columns, axis=1)
    returns_df.columns = list(factors)
    returns_df = returns_df.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    cov = returns_df.cov().to_numpy()
    n = len(factors)
    if n == 1:
        return np.array([1.0]), "single-factor: weight fixed to 1"

    def objective(weights: np.ndarray) -> float:
        return float(weights.T @ cov @ weights)

    bounds = tuple((0.0, 1.0) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda x: float(np.sum(x) - 1)},)
    result = minimize(
        objective,
        np.ones(n) / n,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 10000, "ftol": 1e-12},
    )
    if not result.success:
        # equal weights are always feasible; report instead of silently failing
        return np.ones(n) / n, f"optimizer failed ({result.message}); equal weights used"
    return np.clip(result.x, 0.0, 1.0), "ok"


def combine_weights(factors: dict[str, pd.DataFrame], weights: np.ndarray) -> pd.DataFrame:
    combined = None
    for (name, panel), w in zip(factors.items(), weights):
        term = w * panel
        combined = term if combined is None else combined + term
    if combined is None:
        raise ValueError("no factor to combine")
    return combined


def cumulative(return_line: pd.Series) -> pd.Series:
    return return_line.fillna(0).cumsum()