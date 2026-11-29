"""§3 低频因子开发 — the low-frequency factors of the source project.

The README defines four factor expressions (``N`` is the look-back window):

f1 市场情绪 ARBR          ``AR - BR`` with
                          ``AR = sum(H-O, N) / sum(O-L, N) * 100``
                          ``BR = sum(H-YC, N) / sum(YC-L, N) * 100``  (YC = prior close)
f2 市场活跃度            ``ts_Mean(Volume, N)``
f3 短期价格变动          ``ts_Mean(Close - Open, N)``
DRV 日收益波动           ``std(Close / ts_Delay(Close, 1) - 1, N)`` (README: 30 days)

Every factor is a time-series (per-stock) expression in the source's factor
language, evaluated on the daily panel and then put on the same cross-sectional
footing the source uses for its high-frequency factors:
``factor.fillna(0) -> pn_TransNorm -> resample('1D').mean().fillna(0)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import pn_TransNorm, ts_decay, ts_delay, ts_mean, ts_sum

# README uses a 30-day window for the daily-return volatility factor; no window
# is stated for f1-f3, so the high-frequency factors' 15-day default is reused.
DEFAULT_N = 15
DRV_N = 30

FACTOR_DOC = {
    "市场情绪因子_ARBR": "AR - BR, AR = sum(H-O)/sum(O-L)*100, BR = sum(H-YC)/sum(YC-L)*100",
    "市场活跃度因子": "ts_Mean(Volume, N)",
    "短期价格变动因子": "ts_Mean(Close - Open, N)",
    "日收益波动因子": "std(Close/ts_Delay(Close,1)-1, N)",
}


def _pc_change(close: pd.DataFrame) -> pd.DataFrame:
    return close / ts_delay(close, 1) - 1


def arbr(
    high: pd.DataFrame, low: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame, n: int = DEFAULT_N
) -> pd.DataFrame:
    yc = ts_delay(close, 1)
    strong = (high - open_).clip(lower=0).rolling(n).sum()
    ar = strong / (open_ - low).rolling(n).sum() * 100
    # BR's sums only accumulate days where the price did break the prior close
    br_up = (high - yc).where(high > yc, 0.0).rolling(n).sum()
    br_dn = (yc - low).where(low < yc, 0.0).rolling(n).sum()
    br = br_up / br_dn * 100
    return ar - br


def activity(volume: pd.DataFrame, n: int = DEFAULT_N) -> pd.DataFrame:
    return ts_mean(volume, n)


def short_term_change(
    close: pd.DataFrame, open_: pd.DataFrame, n: int = DEFAULT_N
) -> pd.DataFrame:
    return ts_mean(close - open_, n)


def daily_return_vol(close: pd.DataFrame, n: int = DRV_N) -> pd.DataFrame:
    # source operator ts_Stdev is rolling(...).std(), i.e. ddof=1
    return _pc_change(close).rolling(n).std()


def all_factors(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    n: int = DEFAULT_N,
    drv_n: int = DRV_N,
) -> dict[str, pd.DataFrame]:
    """Raw daily factor panels, before cross-sectional normalization."""
    return {
        "市场情绪因子_ARBR": arbr(high, low, open_, close, n),
        "市场活跃度因子": activity(volume, n),
        "短期价格变动因子": short_term_change(close, open_, n),
        "日收益波动因子": daily_return_vol(close, drv_n),
    }


def normalize_daily(factor: pd.DataFrame) -> pd.DataFrame:
    """The source's ``fillna(0) -> pn_TransNorm`` step on the daily panel."""
    return pn_TransNorm(factor.replace([np.inf, -np.inf], np.nan).fillna(0))


def winsorize_cs(factor: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    lo = factor.quantile(lower, axis=1)
    hi = factor.quantile(upper, axis=1)
    lo_df = pd.DataFrame(
        np.repeat(lo.to_numpy()[:, None], factor.shape[1], axis=1),
        index=factor.index,
        columns=factor.columns,
    )
    hi_df = pd.DataFrame(
        np.repeat(hi.to_numpy()[:, None], factor.shape[1], axis=1),
        index=factor.index,
        columns=factor.columns,
    )
    return factor.clip(lower=lo_df, upper=hi_df, axis=None)


def describe(factor: pd.DataFrame, chunks: int = 4) -> pd.DataFrame:
    """Coverage diagnostics of a raw factor panel (NaN share by sub-period)."""
    n = len(factor.index)
    rows = []
    for i in range(chunks):
        part = factor.iloc[i * n // chunks : (i + 1) * n // chunks]
        rows.append(
            {
                "start": part.index.min().date(),
                "end": part.index.max().date(),
                "nan_share": round(float(part.isna().to_numpy().mean()), 4),
                "zero_share": round(float((part == 0).to_numpy().mean()), 4),
                "cs_mean": round(float(part.mean(axis=1).mean()), 4),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "FACTOR_DOC",
    "all_factors",
    "arbr",
    "activity",
    "short_term_change",
    "daily_return_vol",
    "normalize_daily",
    "winsorize_cs",
    "describe",
    "ts_decay",
    "ts_sum",
]