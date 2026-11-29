# Reproduction of B1ueDrops/quant_strategy — §3 & §4

Public, runnable reproduction of two chapters of
[B1ueDrops/quant_strategy](https://github.com/B1ueDrops/quant_strategy):

* **§3 低频因子开发** — 市场情绪因子 ARBR, 市场活跃度因子, 短期价格变动因子,
  日收益波动因子, and the low-frequency factor correlation matrix.
* **§4 多因子组合与回测** — Sharpe-ratio weighted combination and the
  Markowitz (long-only minimum-variance) combination, evaluated in and out of
  sample.

The source project ships no data (its notebook reads a private CSI 500 minute
MATLAB dump identified by internal `LocalID` numbers), so the factors are
rebuilt from the public Eastmoney daily quote API and evaluated on the
whole-market main-board cross section, applying **the source's own evaluation
machinery unchanged**: `TotalRet = (Close-Open)/Open`, Panel Normalization
(`pn_TransNorm`), long/short factor returns with a 2-day lag and 0.05% cost,
`SR = mean/std × 15`, 5 quantile portfolios.

See **[REPRO.md](REPRO.md)** for the method-by-method mapping, the source
numbers, the reproduced numbers and the interpretation of the differences.

## Headline results (out-of-sample 2019-10-16 … 2022-05-12)

| factor / combination | SR (source definition) | SR (look-ahead-free return) | source README |
| --- | --- | --- | --- |
| ARBR 市场情绪 | 2.710 | 1.956 | 2.021 |
| 市场活跃度 | 0.570 | 0.462 | 1.049 |
| 短期价格变动 | 1.969 | 1.175 | 1.412 |
| 日收益波动 DRV | 0.572 | 0.858 | — |
| 夏普加权组合 | 1.849 | 1.507 | 1.374 |
| 马科维茨组合 | 2.877 | 1.817 | 2.346 |

Method parity, not number parity: the source's private data and universe are not
public. See REPRO.md §4–§6 for the source口径 issues this exposes.

## Run

```bash
pip install -r requirements.txt
python fetch_data.py                     # ~3.2k stocks, cached under data/
python run_repro.py                      # -> results/ (+ figures, tables, JSON)
```

`fetch_data.py` stores one CSV per stock under `data/cache/` and the assembled
panel under `data/panel_all.pkl`; re-runs reuse the cache. `run_repro.py` writes
`results/performance_all.csv`, `results/summary_all.json`, the correlation
matrix and all charts under `results/figures/`.

Options (`python run_repro.py --help`): sample windows (`--in-start 2017-04-28`
`--in-end 2019-10-15` `--out-start 2019-10-16` `--out-end 2022-05-12`), `--q 5`,
`--cost 0.0005`, `--lag 2`, factor windows `--n 15`, `--drv-n 30`.

## Layout

```
fetch_data.py            download + cache the daily panel
run_repro.py             §3 + §4 evaluation, writes results/
src/qsrepro/
  data.py                universe / panel download, TotalRet
  backtest.py            source evaluation toolkit (pn_TransNorm, get_factor_return,
                         get_sr, get_ar, get_to, get_quantile_return)
  factors.py             §3 factor definitions
  combine.py             §4 Sharpe-weighted and Markowitz combinations
  plotting.py            charts matching the source's two chart types
```

## Reproduction status

The source's own numbers for §3/§4 (from its README) are:

| item | in-sample | out-of-sample |
| --- | --- | --- |
| ARBR 市场情绪 | SR 2.964 / AR 0.171 / TO 0.043 / DIR 1 | SR 2.021 / AR 0.125 / TO 0.043 / DIR 1 |
| 市场活跃度 | SR 2.132 / AR 0.186 / TO 0.024 / DIR −1 | SR 1.049 / AR 0.128 / TO 0.024 / DIR −1 |
| 短期价格变动 | SR 2.087 / AR 0.226 / TO 0.182 / DIR −1 | SR 1.412 / AR 0.209 / TO 0.182 / DIR −1 |
| 日收益波动 (DRV) | not reported | not reported |
| 夏普率加权组合 | (out-of-sample only) | SR 1.374 / AR 0.084 / TO 0.863 / DIR −1 |
| 马科维茨组合 | (out-of-sample only) | SR 2.346 / AR 0.178 / TO 0.993 / DIR −1 |

The reproduced numbers live in `results/performance_all.csv` and REPRO.md.