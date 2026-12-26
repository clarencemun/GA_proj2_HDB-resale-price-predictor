"""Report figures.  python -m hdb_resale.figures  (after hdb_resale.train)"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import config, premium  # noqa: E402
from .features import model_frame  # noqa: E402
from .model import HedonicIndex  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
FIGURES = config.REPORTS / "figures"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
})


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    return fig


def price_index(df: pd.DataFrame):
    idx = HedonicIndex().fit(df).index_
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(idx.index, idx.values, color=BLUE, lw=2)
    ax.axhline(100, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    low, peak = idx.idxmin(), idx[:idx.idxmin()].idxmax()
    for when, label, offset, ha in ((idx.index[-1], f"{idx.iloc[-1]:.0f}", (7, 0), "left"),
                                    (peak, f"{idx[peak]:.0f}, {peak:%b %Y}", (8, 2), "left"),
                                    (low, f"{idx[low]:.0f}, {low:%b %Y}", (0, -12), "center")):
        ax.plot(when, idx[when], "o", color=BLUE, ms=7, mec="white", mew=2)
        ax.annotate(label, (when, idx[when]), xytext=offset, textcoords="offset points", ha=ha, va="center")
    fall = 100 * (1 - idx[low] / idx[peak])
    ax.set_title(f"Like-for-like HDB resale prices fell {fall:.0f}% from their {peak:%Y} peak, then recovered")
    ax.set_ylabel(f"Price index ({idx.index[0]:%b %Y} = 100)")
    ax.grid(axis="x", visible=False)
    ax.margins(x=0.06)
    ax.set_ylim(bottom=idx.min() - 2)
    return _save(fig, "price_index.png")


def accuracy(metrics: dict):
    rows = [("Town median per sqm\n(by hand)", "baseline"), ("Hedonic regression", "hedonic"),
            ("Valuer", "valuer"), ("Valuer, index\nrefreshed monthly", "valuer_fresh_index")]
    vals = [100 * metrics["out_of_time"][k]["median_ape"] for _, k in rows]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, height=0.42, color=BLUE)
    for yi, v in zip(y, vals):
        ax.text(v + 0.15, yi, f"{v:.1f}%", va="center")
    ax.set_yticks(y, [r[0] for r in rows], color=TEXT)
    ax.set_xlabel("Typical (median) error on sales in the six months after training ends")
    ax.set_title("Out-of-time error by method")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.12)
    return _save(fig, "accuracy.png")


def horizon(oot: pd.DataFrame):
    oot = oot.assign(ahead=(oot["month"].dt.year - oot["cutoff"].dt.year) * 12
                     + oot["month"].dt.month - oot["cutoff"].dt.month)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for col, label, colour in (("valuer", "Index frozen at training cut-off", BLUE),
                               ("valuer_fresh_index", "Index refreshed monthly", ORANGE)):
        bias = (100 * (oot[col] / oot["actual"] - 1)).groupby(oot["ahead"]).mean()
        ax.plot(bias.index, bias.values, color=colour, lw=2, marker="o", ms=7, mec="white", mew=2, label=label)
    ax.axhline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.set_title("A market index frozen at the training cut-off drifts within months")
    ax.set_xlabel("Months after training cut-off")
    ax.set_ylabel("Average over- or under-estimate")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.1f}%"))
    ax.legend(loc="lower left")
    ax.grid(axis="x", visible=False)
    return _save(fig, "horizon.png")


def school_boundary(df: pd.DataFrame):
    bins = premium.boundary_bins(df)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(1000, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.errorbar(bins["bin"], bins["pct"], yerr=[bins["pct"] - bins["low"], bins["high"] - bins["pct"]],
                fmt="o", color=BLUE, ms=7, mec="white", mew=2, elinewidth=1.2, ecolor=BLUE)
    ax.annotate("1 km priority line", (1000, ax.get_ylim()[0]), xytext=(-5, 5), textcoords="offset points",
                va="bottom", ha="right", color=MUTED)
    ax.set_title("Flats just inside the 1 km line of a popular school do not sell for more")
    ax.set_xlabel("Distance from the flat to its nearest popular school (m), 50 m bins")
    ax.set_ylabel("Price vs similar flats\nnear the same school\n(bars: 95% interval)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.1f}%"))
    ax.grid(axis="x", visible=False)
    return _save(fig, "school_boundary.png")


def main():
    df = model_frame()
    price_index(df)
    accuracy(json.loads(config.METRICS_FILE.read_text()))
    horizon(pd.read_parquet(config.REPORTS / "backtest_predictions.parquet"))
    school_boundary(df)
    print("figures written to", FIGURES.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
