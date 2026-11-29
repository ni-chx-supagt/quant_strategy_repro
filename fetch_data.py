#!/usr/bin/env python
"""Download (and cache) the daily panel used by the reproduction.

Usage::

    python fetch_data.py [--board all|sh|sz] [--start 2017-04-28] [--end 2022-05-12]

The data is cached under ``data/cache/<code>.csv`` (one file per stock) and the
assembled panel is written to ``data/panel_<board>.pkl``.  Re-running is
cheap: cached stocks are not downloaded again.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from qsrepro import data as qd  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", choices=["all", "sh", "sz"], default="all")
    ap.add_argument("--start", default=qd.DEFAULT_START)
    ap.add_argument("--end", default=qd.DEFAULT_END)
    args = ap.parse_args()

    cache = ROOT / "data" / "cache"
    t0 = time.time()
    print(f"universe -> {cache}/universe.json", flush=True)
    universe = qd.fetch_universe(cache)
    print(f"  {len(universe)} candidate stocks", flush=True)

    print("daily bars:", flush=True)
    panel, names = qd.download_panel(
        cache, start=args.start, end=args.end, board=args.board
    )
    close = qd.to_wide(panel, "Close")
    print(
        f"  panel: {close.shape[1]} stocks x {len(close)} sessions "
        f"({close.index.min().date()} .. {close.index.max().date()})",
        flush=True,
    )
    out = ROOT / "data" / f"panel_{args.board}.pkl"
    qd.save_panel(out, panel)
    (ROOT / "data" / "code_names.json").write_text(
        __import__("json").dumps(names, ensure_ascii=False, indent=0), encoding="utf-8"
    )
    print(f"saved {out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())