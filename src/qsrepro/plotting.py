"""Plotting helpers reproducing the source project's two chart types."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# factor names are Chinese; fall back to ASCII labels when no CJK font exists
_CJK = any(
    family in {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    for family in ("Noto Sans CJK SC", "Noto Sans Mono CJK SC", "WenQuanYi Zen Hei", "SimHei")
)
if _CJK:
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC", "Noto Sans Mono CJK SC", "WenQuanYi Zen Hei", "SimHei",
        "Source Han Sans SC", "DejaVu Sans"
    ]
plt.rcParams["axes.unicode_minus"] = False

SR_FIGSIZE = (6.4, 4.8)  # source: plt.figure()
Q_FIGSIZE = (18, 8)  # source: plt.figure(dpi=300, figsize=(18, 8))


def plot_cumulative(
    return_line: pd.Series, title: str, path: Path, ascii_title: str | None = None
) -> None:
    """Cumulative SR chart of the source (``ax.plot(factor_return_line.cumsum())``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _CJK and ascii_title:
        title = ascii_title
    fig = plt.figure(figsize=SR_FIGSIZE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Return")
    ax.plot(return_line.fillna(0).cumsum())
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_quantiles(quantiles: list[pd.Series], title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(dpi=110, figsize=Q_FIGSIZE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Return")
    for i, line in enumerate(quantiles):
        ax.plot(line.fillna(0).cumsum(), label=f"Q{i + 1}")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def plot_heatmap(
    frame: pd.DataFrame, title: str, path: Path, vmin: float = -1.0, vmax: float = 1.0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * frame.shape[1] + 2), max(4, 0.6 * frame.shape[0] + 2)))
    im = ax.imshow(frame.to_numpy(dtype=float), cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(frame.shape[1]), frame.columns, rotation=45, ha="right")
    ax.set_yticks(range(frame.shape[0]), frame.index)
    for i in range(frame.shape[0]):
        for j in range(frame.shape[1]):
            ax.text(j, i, f"{frame.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)