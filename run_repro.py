#!/usr/bin/env python
"""Re-run §3 (low-frequency factors) and §4 (multi-factor combination).

Usage::

    python run_repro.py [--panels data/panel_all.pkl[,data/panel_sh.pkl...]]
                        [--in-start 2017-04-28] [--in-end 2019-10-15]
                        [--out-start 2019-10-16] [--out-end 2022-05-12]
                        [--q 5] [--cost 0.0005] [--lag 2]

Writes ``results/summary.json``, ``results/*.csv`` and the charts under
``results/figures/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from qsrepro import backtest as bt  # noqa: E402
from qsrepro import combine as cb  # noqa: E402
from qsrepro import data as qd  # noqa: E402
from qsrepro import factors as fac  # noqa: E402
from qsrepro import plotting as pl  # noqa: E402

RES = ROOT / "results"
ASCII = {
    "市场情绪因子_ARBR": "ARBR sentiment",
    "市场活跃度因子": "Activity (VOL mean)",
    "短期价格变动因子": "Short-term price change",
    "日收益波动因子": "Daily return volatility",
}
FIGS = RES / "figures"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="data/panel_all.pkl")
    ap.add_argument(
        "--robust-panels",
        default="data/panel_sh.pkl,data/panel_sz.pkl",
        help="comma separated extra panels used for the robustness checks",
    )
    ap.add_argument("--in-start", default="2017-04-28")
    ap.add_argument("--in-end", default="2019-10-15")
    ap.add_argument("--out-start", default="2019-10-16")
    ap.add_argument("--out-end", default="2022-05-12")
    ap.add_argument("--q", type=int, default=5)
    ap.add_argument("--cost", type=float, default=0.0005)
    ap.add_argument("--lag", type=int, default=2)
    ap.add_argument("--n", type=int, default=fac.DEFAULT_N)
    ap.add_argument("--drv-n", type=int, default=fac.DRV_N)
    return ap.parse_args()


def load_index() -> pd.DataFrame:
    cache = ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / "000905.csv"
    if cached.exists():
        return pd.read_csv(cached)
    index = qd.fetch_index("000905")
    index.to_csv(cached, index=False)
    return index


def build_inputs(panel: pd.DataFrame, index: pd.DataFrame, args: argparse.Namespace):
    open_ = qd.to_wide(panel, "Open")
    close = qd.to_wide(panel, "Close")
    high = qd.to_wide(panel, "High")
    low = qd.to_wide(panel, "Low")
    volume = qd.to_wide(panel, "Volume")

    index_days = pd.to_datetime(index["date"]).sort_values()
    window = (index_days >= pd.Timestamp(args.in_start)) & (index_days <= pd.Timestamp(args.out_end))
    days = pd.DatetimeIndex(index_days[window])

    panel_days = pd.to_datetime(close.index).normalize()
    keep = panel_days.isin(days)
    for name, frame in [
        ("Open", open_), ("Close", close), ("High", high), ("Low", low), ("Volume", volume)
    ]:
        frame.index = panel_days
        frame = frame.loc[keep]
        frame = frame[~frame.index.duplicated(keep="first")].reindex(days)
        if name == "Open":
            open_ = frame
        elif name == "Close":
            close = frame
        elif name == "High":
            high = frame
        elif name == "Low":
            low = frame
        else:
            volume = frame

    # TotalRet exactly as in the source: same-session (Close - Open) / Open,
    # carried forward over suspensions and 0 before listing.
    full_ret = (close - open_) / open_
    full_ret = full_ret.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    raw = fac.all_factors(open_, high, low, close, volume, n=args.n, drv_n=args.drv_n)
    return raw, full_ret, days


def window_stats(
    factor_daily: pd.DataFrame,
    total_ret: pd.DataFrame,
    start: str,
    end: str,
    args: argparse.Namespace,
) -> dict:
    fw = bt.slice_window(factor_daily, start, end)
    trw = bt.slice_window(total_ret, start, end)
    stats = bt.performance(fw, trw, cost=args.cost, lagging_day=args.lag, q=args.q)
    careful = bt.performance(
        fw, trw, cost=args.cost, lagging_day=args.lag, q=args.q, careful_cost=True
    )
    stats["SR_careful_cost"] = careful["SR"]
    return stats


def summarize(stats: dict) -> dict:
    return {k: stats[k] for k in ["SR", "AR", "TO", "DIR", "SR_careful_cost", "SR_x100", "AR_x100"]}


def evaluate_panel(panel: pd.DataFrame, index: pd.DataFrame, args: argparse.Namespace, tag: str):
    raw, full_ret, days = build_inputs(panel, index, args)
    close = qd.to_wide(panel, "Close")

    normalized = {name: fac.normalize_daily(panel_raw) for name, panel_raw in raw.items()}
    out = {"panel": tag, "n_stocks": int(close.shape[1]), "n_days": int(len(days))}
    out["coverage"] = {name: fac.describe(panel_raw).to_dict("records") for name, panel_raw in raw.items()}
    for name in raw:
        bt.align_to_days(normalized[name], days)
        normalized[name] = normalized[name].reindex(days)
    full_ret = full_ret.reindex(days)

    factors_stats = {}
    for name in raw:
        ins = window_stats(normalized[name], full_ret, args.in_start, args.in_end, args)
        oos = window_stats(normalized[name], full_ret, args.out_start, args.out_end, args)
        factors_stats[name] = {"in_sample": summarize(ins), "out_sample": summarize(oos)}
        pl.plot_cumulative(
            ins["return_line"],
            f"{name} In sample Return: Sharpe Ratio = {ins['SR']}",
            FIGS / f"{tag}_{name}_in_sample_sr.png",
            ascii_title=f"{ASCII[name]} In sample Return: Sharpe Ratio = {ins['SR']}",
        )
        pl.plot_quantiles(
            ins["quantiles"], f"{name} In sample Quantile Return",
            FIGS / f"{tag}_{name}_in_sample_q.png",
        )
        pl.plot_cumulative(
            oos["return_line"],
            f"{name} Out of sample Return: Sharpe Ratio = {oos['SR']}",
            FIGS / f"{tag}_{name}_out_sample_sr.png",
            ascii_title=f"{ASCII[name]} Out of sample Return: Sharpe Ratio = {oos['SR']}",
        )
        pl.plot_quantiles(
            oos["quantiles"], f"{name} Out of sample Quantile Return",
            FIGS / f"{tag}_{name}_out_sample_q.png",
        )
    out["factors"] = factors_stats

    # §3.4 low-frequency factor correlation (in-sample return series)
    in_returns = pd.DataFrame(
        {
            name: window_stats(normalized[name], full_ret, args.in_start, args.in_end, args)["return_line"]
            for name in raw
        }
    )
    corr_lf = in_returns.corr()
    out["corr_low_freq"] = corr_lf.round(2).to_dict()
    pl.plot_heatmap(corr_lf, "Low frequency factor correlation (in-sample)", FIGS / f"{tag}_corr_low_freq.png")

    combos: dict[str, dict] = {}
    srs = {name: factors_stats[name]["in_sample"]["SR"] for name in raw}
    # §4.2 Sharpe weighting (weights from in-sample SR, run out of sample)
    sharpe_combo = cb.combine_sharpe(normalized, srs)
    sharpe_combo = bt.align_to_days(sharpe_combo, days)
    sharpe_stats = window_stats(sharpe_combo, full_ret, args.out_start, args.out_end, args)
    combos["sharpe_weighted"] = {
        "weights": srs,
        "in_sample": None,
        "out_sample": summarize(sharpe_stats),
    }
    ins_sharpe = window_stats(sharpe_combo, full_ret, args.in_start, args.in_end, args)
    combos["sharpe_weighted"]["in_sample"] = summarize(ins_sharpe)
    pl.plot_cumulative(
        sharpe_stats["return_line"],
        f"Sharpe weighted Out of sample Return: Sharpe Ratio = {sharpe_stats['SR']}",
        FIGS / f"{tag}_sharpe_weighted_out_sample_sr.png",
        ascii_title=f"Sharpe weighted Out of sample Return: Sharpe Ratio = {sharpe_stats['SR']}",
    )
    pl.plot_quantiles(
        sharpe_stats["quantiles"], "Sharpe weighted Out of sample Quantile Return",
        FIGS / f"{tag}_sharpe_weighted_out_sample_q.png",
    )

    # §4.3 Markowitz, fitted on the in-sample daily values
    in_factor_values = {name: bt.slice_window(normalized[name], args.in_start, args.in_end) for name in raw}
    weights, status = cb.markowitz_weights(in_factor_values)
    combos["markowitz"] = {
        "weights": {name: round(float(w), 4) for name, w in zip(raw, weights)},
        "optimizer": status,
    }
    mkw_combo = bt.align_to_days(cb.combine_weights(normalized, weights), days)
    mkw_stats = window_stats(mkw_combo, full_ret, args.out_start, args.out_end, args)
    combos["markowitz"]["out_sample"] = summarize(mkw_stats)
    combos["markowitz"]["in_sample"] = summarize(
        window_stats(mkw_combo, full_ret, args.in_start, args.in_end, args)
    )
    pl.plot_cumulative(
        mkw_stats["return_line"],
        f"Markowitz Out of sample Return: Sharpe Ratio = {mkw_stats['SR']}",
        FIGS / f"{tag}_markowitz_out_sample_sr.png",
        ascii_title=f"Markowitz Out of sample Return: Sharpe Ratio = {mkw_stats['SR']}",
    )
    pl.plot_quantiles(
        mkw_stats["quantiles"], "Markowitz Out of sample Quantile Return",
        FIGS / f"{tag}_markowitz_out_sample_q.png",
    )
    out["combos"] = combos

    # tables
    rows = []
    for name in raw:
        for win in ["in_sample", "out_sample"]:
            rows.append({"factor": name, "window": win, **factors_stats[name][win]})
    for combo in ["sharpe_weighted", "markowitz"]:
        for win in ["in_sample", "out_sample"]:
            rows.append({"factor": combo, "window": win, **combos[combo][win]})
    table = pd.DataFrame(rows)
    table.to_csv(RES / f"performance_{tag}.csv", index=False)
    return out, table, normalized, full_ret, days


def robustness(
    normalized: dict[str, pd.DataFrame], full_ret: pd.DataFrame, days: pd.DatetimeIndex,
    args: argparse.Namespace,
) -> dict:
    """Sensitivity checks a daily panel needs but the source's minute data did not.

    * ``whole_sample_normalization``: cross-sectional normalization is
      rank-based and point-in-time, so normalizing once on the whole sample and
      normalizing once per window give identical values; this repeats the
      computation on the whole series as an idempotence check.
    """
    wins = {"in_sample": (args.in_start, args.in_end), "out_sample": (args.out_start, args.out_end)}
    result: dict[str, dict] = {"whole_sample_normalization": {}, "disclosed_return": {}}
    for name, panel in normalized.items():
        whole = fac.normalize_daily(panel)
        result["whole_sample_normalization"][name] = {
            win: summarize(window_stats(whole, full_ret, s, e, args)) for win, (s, e) in wins.items()
        }
    return result


def disclosed_sensitivity(
    normalized: dict[str, pd.DataFrame], data: dict, args: argparse.Namespace
) -> dict:
    """Same §3/§4 statistics with a look-ahead-free, overnight-inclusive return."""
    ret = qd.disclosed_returns(data)
    ret = ret.reindex(sorted(set(ret.index) & set(next(iter(normalized.values())).index)))
    wins = {"in_sample": (args.in_start, args.in_end), "out_sample": (args.out_start, args.out_end)}
    out: dict[str, dict] = {}
    for name, panel in normalized.items():
        out[name] = {win: summarize(window_stats(panel, ret, s, e, args)) for win, (s, e) in wins.items()}
    srs = {name: out[name]["in_sample"]["SR"] for name in normalized}
    combo = bt.align_to_days(cb.combine_sharpe(normalized, srs), ret.index)
    out["sharpe_weighted"] = {
        win: summarize(window_stats(combo, ret, s, e, args)) for win, (s, e) in wins.items()
    }
    in_vals = {name: bt.slice_window(panel, args.in_start, args.in_end) for name, panel in normalized.items()}
    weights, _ = cb.markowitz_weights(in_vals)
    mkw = bt.align_to_days(cb.combine_weights(normalized, weights), ret.index)
    out["markowitz"] = {
        win: summarize(window_stats(mkw, ret, s, e, args)) for win, (s, e) in wins.items()
    }
    out["_weights"] = {name: round(float(w), 4) for name, w in zip(normalized, weights)}
    return out


def main() -> int:
    args = parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    index = load_index()
    panel = qd.load_panel(ROOT / args.panels)
    tag = Path(args.panels).stem.replace("panel_", "")
    print(f"panel {tag}: {qd.to_wide(panel, 'Close').shape}", flush=True)

    out, table, normalized, full_ret, days = evaluate_panel(panel, index, args, tag)
    out["config"] = {
        "panel": args.panels,
        "in_sample": [args.in_start, args.in_end],
        "out_sample": [args.out_start, args.out_end],
        "q": args.q,
        "cost": args.cost,
        "lagging_day": args.lag,
        "n": args.n,
        "drv_n": args.drv_n,
        "sr_scaling": "mean/std*15 (source)",
        "total_ret": "close-to-open of most recent session, ffilled, 0 before listing",
    }
    out["robustness"] = robustness(normalized, full_ret, days, args)
    out["robustness"]["disclosed_return"] = disclosed_sensitivity(normalized, panel, args)
    print(table.to_string(index=False), flush=True)

    summary_path = RES / f"summary_{tag}.json"
    summary_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())