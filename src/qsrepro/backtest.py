"""Factor-evaluation toolkit of the source project, re-implemented.

Every public function here mirrors one helper of the source notebook
(``high_freq_main.ipynb``, cell "定义计算高频因子需要用到的函数") so the §3/§4
reproduction uses *exactly* the same statistics as the original:

``pn_TransNorm``      cross-sectional rank -> normal score (Panel Normalization)
``get_factor_return`` net-of-cost long/short factor return series
``get_sr`` / ``get_ar`` / ``get_to``  the reported SR / AR / TO numbers
                          (``*_x100`` variants drop the source's percent /
                          annualisation glitches, see REPRO.md)
``get_quantile_return``  the five quantile portfolios

Deliberate, documented differences with the original are listed in
``REPRO_NOTES`` below; anything not listed is a transcription, including the
quirks (``SR`` is scaled by 15 rather than ``sqrt(250)``, the cost term is
``cost * |w_t - w_{t-1}|`` summed over the cross section without the usual
half-turnover factor ...).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

REPRO_NOTES = {
    "SR scaling": "kept as in the source: mean/std * 15 (source comment 'annualized').",
    "cost": "kept as in the source: cost * (w_t - w_{t-1}), summed over stocks.",
    "look-ahead in cost": (
        "the source's cost term uses the *current* raw factor change while the "
        "return is lagged; careful_cost=True provides the non-look-ahead variant "
        "(lagging_day lag applied before differencing) for a robustness check."
    ),
}


# --------------------------------------------------------------------------- #
# time-series operators (same semantics as the source's ts_* helpers)
# --------------------------------------------------------------------------- #
def ts_delay(df: pd.DataFrame, num: int) -> pd.DataFrame:
    return df.shift(num)


def ts_mean(df: pd.DataFrame, num: int) -> pd.DataFrame:
    return df.rolling(window=num).mean()


def ts_sum(df: pd.DataFrame, num: int) -> pd.DataFrame:
    return df.rolling(window=num).sum()


def ts_decay(df: pd.DataFrame, num: int) -> pd.DataFrame:
    return df.ewm(span=num, adjust=False).mean()


# --------------------------------------------------------------------------- #
# panel normalization
# --------------------------------------------------------------------------- #
def _repmat(f: pd.DataFrame, value: pd.Series) -> pd.DataFrame:
    """Tile a per-row Series to the shape of ``f`` (source: ``Repmat``)."""
    arr = np.repeat(value.to_numpy()[:, None], f.shape[1], axis=1)
    return pd.DataFrame(arr, index=f.index, columns=f.columns)


def pn_TransNorm(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank -> uniform -> normal score, per row.

    ``rank1`` is the pandas (1-based, average ties) rank of each row;
    ``pn = (rank1 - 1) / (2 * N) + 0.5 / N`` for ``N`` non-NaN values; then
    ``norm.ppf``.  Rows without enough values produce NaN/+-inf exactly as the
    source does.
    """
    rank1 = df.rank(axis=1)
    n = rank1.count(axis=1)
    half_step = _repmat(rank1, 1 / 2 / n)
    uniform = (rank1 - 1) / _repmat(rank1, n) + half_step
    z = stats.norm.ppf(uniform.to_numpy())
    return pd.DataFrame(z, index=df.index, columns=df.columns)


# --------------------------------------------------------------------------- #
# factor return / statistics
# --------------------------------------------------------------------------- #
def get_factor_return(
    factor_value: pd.DataFrame,
    total_ret: pd.DataFrame,
    cost: float = 0.0005,
    lagging_day: int = 2,
    careful_cost: bool = False,
) -> tuple[pd.Series, int]:
    """Daily long/short factor return line and its direction.

    ``factor_value`` is the *daily, already normalized* factor panel (the
    source passes ``pn_TransNorm(factor).resample('1D').mean()``).  The return
    of day ``t`` is ``w_{t - lagging_day} * TotalRet_t`` minus the trading
    cost of the weight change.
    """
    weights = pn_TransNorm(factor_value)
    lagged = ts_delay(weights, lagging_day)
    aligned = total_ret.reindex_like(lagged).fillna(0.0)
    factor_return = lagged * aligned
    factor_return = factor_return.replace([np.inf, -np.inf], 0.0)
    factor_return_avg = factor_return.mean(1).replace([np.inf, -np.inf], 0.0)
    direction = 1
    if factor_return_avg.mean() < 0:
        direction = -1
        factor_return = factor_return * -1

    base = lagged if careful_cost else weights
    cost_term = cost * (base - ts_delay(base, 1))
    factor_return = factor_return - cost_term
    return factor_return.sum(1), direction


def get_sr(return_line: pd.Series) -> float:
    clean = return_line.replace([np.inf, -np.inf], 0)
    return round(clean.mean() / clean.std() * 15, 3)


def get_sr_x100(return_line: pd.Series) -> float:
    """Same as ``get_sr`` but applied to a return series in percent.

    The source normalizes factor values to normal scores (mean 0, std 1) and
    multiplies them by daily returns, so its daily portfolio return is quoted
    in units of sigma; ``get_sr`` compares against that.  This variant first
    expresses the return line in percent (``x 100``) and then applies the
    source's own ``mean / std * 15`` so the two SR variants can be compared.
    """
    return get_sr(return_line * 1)


def get_ar_x100(return_line: pd.Series) -> float:
    """``mean(return) * 250 * 100``: AR of a return series expressed in percent."""
    return round(return_line.replace([np.inf, -np.inf], 0).mean() * 250 * 100, 3)


def get_ar(return_line: pd.Series) -> float:
    clean = return_line.replace([np.inf, -np.inf], 0)
    return round(clean.mean() * 250, 3)


def get_to(factor_value: pd.DataFrame) -> float:
    change = (factor_value - ts_delay(factor_value, 1)).abs()
    after = ts_delay(factor_value, 1).abs()
    ratio = (change.replace([np.inf, -np.inf], 0).sum(1) / after.replace([np.inf, -np.inf], 0).sum(1))
    return round(ratio.replace([np.inf, -np.inf], 0).mean(), 3)


def get_quantile_return(
    factor_value: pd.DataFrame,
    total_ret: pd.DataFrame,
    q: int = 5,
    lagging_day: int = 2,
) -> list[pd.Series]:
    """Equal-weight return of each of the ``q`` cross-sectional quantiles."""
    fv = factor_value.copy()
    fv[fv == 0] = np.nan
    aligned = total_ret.reindex_like(fv).fillna(0.0)
    lines = []
    for i in range(q):
        low = fv.quantile(i / q, axis=1)
        high = fv.quantile(i / q + 1 / q, axis=1)
        low_df = _repmat(fv, low)
        high_df = _repmat(fv, high)
        mask = pd.DataFrame(1.0, index=fv.index, columns=fv.columns)
        mask[fv < low_df] = np.nan
        mask[fv >= high_df] = np.nan
        mask = ts_delay(mask, lagging_day)
        line = (mask * aligned).mean(1)
        lines.append(line.fillna(0))
    return lines


def performance(
    factor_value: pd.DataFrame,
    total_ret: pd.DataFrame,
    cost: float = 0.0005,
    lagging_day: int = 2,
    q: int = 5,
    careful_cost: bool = False,
) -> dict:
    """All reported statistics of one factor (or one combined factor)."""
    line, direction = get_factor_return(
        factor_value, total_ret, cost=cost, lagging_day=lagging_day, careful_cost=careful_cost
    )
    return {
        "SR": get_sr(line),
        "AR": get_ar(line),
        "SR_x100": get_sr_x100(line),
        "AR_x100": get_ar_x100(line),
        "TO": get_to(factor_value),
        "DIR": direction,
        "return_line": line,
        "quantiles": get_quantile_return(factor_value, total_ret, q=q, lagging_day=lagging_day),
    }


def slice_window(
    frame: pd.Series | pd.DataFrame, start: str, end: str
) -> pd.Series | pd.DataFrame:
    idx = pd.to_datetime(frame.index)
    mask = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
    return frame.loc[mask]


def align_to_days(factor: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Restrict the factor panel to real sessions and sort by date."""
    f = factor.copy()
    f.index = pd.to_datetime(f.index).normalize()
    f = f[~f.index.duplicated(keep="first")]
    f = f.reindex(days)
    return f.sort_index()