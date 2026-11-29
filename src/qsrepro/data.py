"""Public-data replacement for the private CICC data files used by the source project.

The source project (``B1ueDrops/quant_strategy``) ships no data: its notebook
reads proprietary minute-bar MATLAB files (``data/minute_data/<year>/...``)
whose ``LocalID`` column is a numeric id that no public source exposes, and
``446.csv`` (its stock universe) is not included either.  The low-frequency
factors of §3 only need daily OHLCV, so this module rebuilds an equivalent
daily panel from the public Eastmoney (东方财富) quote API:

* universe: every Shanghai (60xxxx) and Shenzhen main-board / small-cap
  (000/001/002/003) listing tradable today -- about 3.2k stocks.  The
  project's own universe file (``446.csv``, CSI 500 members) is not public
  and neither is the index's 2017 constituent list, so the factors are
  evaluated on a much wider cross section instead of an approximation of the
  CSI 500.  Stocks listed after the sample starts are kept (their factors are
  simply NaN/0 until enough history exists).  The panel is survivorship
  biased in the usual way: shares delisted before 2026 are missing.
* prices: unadjusted (不复权) daily bars.  Adjustment would silently drop the
  overnight gaps that ``TotalRet = (Close - Open) / Open`` and the cross
  sectional factor ranks are built on; the source project used raw bar data too.
* ``TotalRet``: the source computes ``(Close - Open) / Open`` on the current
  minute row (resampled to a daily mean for the factor test).  A daily panel
  has rows (suspended sessions) and cells (before listing) the minute panel
  does not have, so ``TotalRet`` is the close-to-open return of the most
  recently completed session (forward-filled, 0 before listing), which equals
  the source expression on a fully populated row and is never look-ahead on a
  suspended one.

Only the standard library is used for downloading so that ``fetch_data.py``
runs before any dependency is installed.
"""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

KLINE_URL = (
    "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    "?secid={secid}&fields1=f1&fields2=f51,f52,f53,f54,f55,f56,f57"
    "&klt=101&fqt=0&beg=20100101&end=20500101"
)
CLIST_URL = (
    "https://push2.eastmoney.com/api/qt/clist/get"
    "?pn={pn}&pz=100&po=1&np=1&fltt=2&invt=2&fid=f12"
    "&fs={fs}&fields=f12,f13,f14"
)
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
COLUMNS = ["date", "open", "close", "high", "low", "volume", "amount"]
FIELDS = ["Open", "Close", "High", "Low", "Volume", "Amount"]

# §3/§4 evaluation window used in the report's abstract.
DEFAULT_START = "2017-04-28"
DEFAULT_END = "2022-05-12"
MAX_GAP_DAYS = 30


def secid(code: str) -> str:
    """Eastmoney market prefix: 1 = Shanghai, 0 = Shenzhen."""
    market = "1" if code.startswith("6") else "0"
    return f"{market}.{code}"


def _get(url: str, tries: int = 4, timeout: float = 20.0) -> str | None:
    """GET ``url`` through curl (urllib intermittently stalls on this host)."""
    last = ""
    for attempt in range(tries):
        proc = subprocess.run(
            [
                "curl", "-s", "--compressed", "--max-time", str(int(timeout)),
                "-A", HEADERS["User-Agent"], "-e", HEADERS["Referer"], url,
            ],
            capture_output=True,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.decode("utf-8", "replace")
        last = proc.stderr.decode("utf-8", "replace")[:120]
        time.sleep(1.0 * (attempt + 1))
    print(f"  giving up on {url[:80]} ({last})", flush=True)
    return None


def fetch_index(code: str = "000905") -> pd.DataFrame:
    """Daily bars of an index (default: CSI 500, 中证500)."""
    text = _get(KLINE_URL.format(secid=secid(code)))
    if text is None:
        raise RuntimeError(f"could not download index {code}")
    return _parse_klines(json.loads(text))


def _parse_klines(payload: dict) -> pd.DataFrame:
    rows = payload.get("data") and payload["data"].get("klines")
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    parsed = [r.split(",") for r in rows]
    df = pd.DataFrame(parsed, columns=COLUMNS)
    for col in COLUMNS[1:]:
        df[col] = df[col].astype(float)
    return df


def _is_main_board(code: str, market: str) -> bool:
    if market == "1":
        return code.startswith("60")
    if market == "0":
        return code[:3] in {"000", "001", "002", "003"}
    return False


def fetch_spot_universe() -> dict[str, str]:
    """Fallback universe when the board scrape is unavailable.

    All Shanghai main-board and Shenzhen main/small-cap listings that are
    tradable now.  It is broader than the CSI 500 and is only a backup.
    """
    codes: dict[str, str] = {}
    fs = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"
    for pn in range(1, 70):
        text = _get(CLIST_URL.format(pn=pn, fs=fs))
        if text is None:
            break
        data = json.loads(text).get("data")
        if not data or not data["diff"]:
            break
        for item in data["diff"]:
            code, market = item["f12"], str(item["f13"])
            if market == "1" and code.startswith("60"):
                codes[code] = item.get("f14", "")
            elif market == "0" and code[:3] in {"000", "001", "002", "003"}:
                codes[code] = item.get("f14", "")
        if pn * 100 >= data["total"]:
            break
    return codes


def fetch_universe(cache_dir: Path) -> dict[str, str]:
    """Universe of the reproduction; cached in ``cache_dir/universe.json``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "universe.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    members = fetch_spot_universe()
    path.write_text(json.dumps(members, ensure_ascii=False, indent=0), encoding="utf-8")
    return members


def download_stock(code: str, cache_dir: Path) -> tuple[str, pd.DataFrame | None]:
    path = cache_dir / f"{code}.csv"
    if path.exists():
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"])
        return code, df
    text = _get(KLINE_URL.format(secid=secid(code)))
    if text is None:
        return code, None
    df = _parse_klines(json.loads(text))
    if df.empty:
        return code, df
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return code, df


def download_panel(
    cache_dir: Path,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    workers: int = 8,
    board: str = "all",
) -> tuple[dict, dict[str, str]]:
    """Download (or reuse the cached) daily panel of the universe.

    Stocks without any bar inside ``[start, end]`` are dropped; the rest keep
    their full history so that 30-day rolling windows are already warm at
    ``start``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    universe = fetch_universe(cache_dir)
    codes = sorted(universe)
    if board == "sh":
        codes = [c for c in codes if c.startswith("6")]
    elif board == "sz":
        codes = [c for c in codes if not c.startswith("6")]

    frames: dict[str, pd.DataFrame] = {}
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_stock, c, cache_dir): c for c in codes}
        for done, fut in enumerate(futures, 1):
            code, df = fut.result()
            if df is None:
                failed.append(code)
            elif not df.empty:
                frames[code] = df
            if done % 100 == 0:
                print(f"  downloaded {done}/{len(codes)}", flush=True)

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    kept = {
        c: df
        for c, df in frames.items()
        if not df[(df.date >= start_ts) & (df.date <= end_ts)].empty
    }
    panel: dict[str, pd.DataFrame] = {}
    panel["fields"] = FIELDS
    for field in ["open", "close", "high", "low", "volume", "amount"]:
        wide = pd.concat(
            {c: df.set_index(pd.to_datetime(df.date))[field] for c, df in kept.items()},
            axis=1,
        )
        wide = wide.loc[~wide.index.duplicated(keep="first")].sort_index()
        panel[field.capitalize()] = wide
    if failed:
        print(f"  {len(failed)} downloads failed and were skipped: {failed[:10]}", flush=True)
    return panel, {c: universe.get(c, "") for c in kept}


def save_panel(fp: Path, data: dict) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(data, fp)


def load_panel(fp: Path) -> dict:
    return pd.read_pickle(fp)


def to_wide(data: dict, field: str) -> pd.DataFrame:
    """Extract one field ("Open", "Close", ...) from the stacked panel."""
    if isinstance(data[field], pd.DataFrame):
        return data[field]
    raise TypeError(f"field {field!r} is not a frame")


def daily_returns(data: pd.DataFrame) -> pd.DataFrame:
    """``TotalRet`` of the source, computed on a daily panel.

    ``(Close - Open) / Open`` for the most recently completed session of each
    stock; forward-filled across suspensions, 0 before the first session.
    """
    close = to_wide(data, "Close")
    open_ = to_wide(data, "Open")
    total = (close - open_) / open_
    total = total.replace([np.inf, -np.inf], np.nan)
    return total.ffill().fillna(0.0)


def disclosed_returns(data: dict) -> pd.DataFrame:
    """Look-ahead-free ``TotalRet`` for a daily panel.

    ``Close / Close.shift(1) - 1`` from raw (unadjusted) closes: the actual
    close-to-close move of the session, which includes the overnight move that
    ``(Close - Open) / Open`` on the *same* day would otherwise leak into the
    signal.  No return is recorded across a suspension longer than
    ``MAX_GAP_DAYS``.  This variant is a sensitivity check documented in
    REPRO.md, not the source's definition.
    """
    close = to_wide(data, "Close")
    prev = close.shift(1)
    ret = close / prev - 1
    ret = ret.replace([np.inf, -np.inf], np.nan)
    gap = (close.index.to_series().diff().dt.days > MAX_GAP_DAYS).to_numpy()
    ret.loc[gap] = np.nan
    return ret.fillna(0.0)


def trading_day_mask(data: pd.DataFrame, index: pd.DataFrame) -> pd.Series:
    """Rows of real sessions: days on which the index itself printed a bar."""
    close = to_wide(data, "Close")
    days = pd.to_datetime(index["date"])
    return pd.Series(close.index.normalize().isin(days), index=close.index)