"""Out-of-time evaluation.

A pricing tool is always used on sales that happen after its training data
ends, so every model is scored on the six months following its cut-off, for
four successive cut-offs. A random split is reported once, only so the number
can be compared with the original Kaggle-style score.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .model import HedonicIndex, Valuer, metrics

FOLD_MONTHS = 6
N_FOLDS = 4


def folds(df: pd.DataFrame, n_folds: int = N_FOLDS, fold_months: int = FOLD_MONTHS):
    """Yield (cutoff, train_mask, test_mask); test is the `fold_months` after cutoff."""
    last = df["month"].max()
    for k in range(n_folds, 0, -1):
        test_end = last - pd.DateOffset(months=fold_months * (k - 1))
        cutoff = test_end - pd.DateOffset(months=fold_months)
        yield cutoff, (df["month"] <= cutoff).to_numpy(), \
            ((df["month"] > cutoff) & (df["month"] <= test_end)).to_numpy()


def median_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What an agent might do by hand: median price per sqm for the same town and
    flat type over the last 12 months, times the flat's area."""
    recent = train[train["month"] > train["month"].max() - pd.DateOffset(months=12)]
    psm = recent["resale_price"] / recent["floor_area_sqm"]
    by_group = psm.groupby([recent["town"].astype(str), recent["flat_type"].astype(str)]).median()
    keys = pd.MultiIndex.from_arrays([test["town"].astype(str), test["flat_type"].astype(str)])
    rate = pd.Series(by_group.reindex(keys).to_numpy(), index=test.index).fillna(psm.median())
    return (rate * test["floor_area_sqm"]).to_numpy()


def run(df: pd.DataFrame, verbose: bool = True) -> dict:
    # The index a monthly refresh would have had: estimated on all data, read
    # with a one-month lag so no fold sees its own month's level.
    full_index = HedonicIndex().fit(df)
    out = []
    for cutoff, tr, te in folds(df):
        train, test = df[tr], df[te]
        valuer = Valuer().fit(train)
        lagged_level = full_index.level(test["month"] - pd.DateOffset(months=1))
        preds = {
            "baseline": median_baseline(train, test),
            "hedonic": valuer.hedonic_.predict(test),
            "valuer": valuer.predict(test),
            "valuer_fresh_index": valuer.predict(test, index_level=lagged_level),
        }
        frame = pd.DataFrame({"id": test["id"], "month": test["month"], "cutoff": cutoff,
                              "actual": test["resale_price"], **preds})
        out.append(frame)
        if verbose:
            print(f"cutoff {cutoff:%Y-%m}  train {tr.sum():,}  test {te.sum():,}  "
                  + "  ".join(f"{k} {metrics(test['resale_price'], v)['mape']:.2%}" for k, v in preds.items()))
    oot = pd.concat(out, ignore_index=True)
    models = ["baseline", "hedonic", "valuer", "valuer_fresh_index"]
    result = {
        "folds": [f"{c:%Y-%m}" for c in sorted(oot["cutoff"].unique())],
        "fold_months": FOLD_MONTHS,
        "out_of_time": {m: metrics(oot["actual"], oot[m]) for m in models},
        "by_fold": {f"{c:%Y-%m}": {m: metrics(g["actual"], g[m]) for m in models}
                    for c, g in oot.groupby("cutoff")},
    }

    # Interval: quantiles of the log error, set on the first three folds and
    # checked on the last one before being re-estimated on all four.
    log_err = np.log(oot["actual"] / oot["valuer"])
    last = oot["cutoff"] == oot["cutoff"].max()
    lo, hi = np.quantile(log_err[~last], [0.1, 0.9])
    result["interval_80"] = {
        "coverage_on_last_fold": float(((log_err[last] >= lo) & (log_err[last] <= hi)).mean()),
        "low": float(np.quantile(log_err, 0.1)), "high": float(np.quantile(log_err, 0.9)),
    }

    train, test = train_test_split(df, test_size=0.2, random_state=42)
    result["random_split"] = {"valuer": metrics(test["resale_price"], Valuer().fit(train).predict(test)),
                              "hedonic": metrics(test["resale_price"], HedonicIndex().fit(train).predict(test))}
    if verbose:
        for m in models:
            r = result["out_of_time"][m]
            print(f"{m:<20} MAE ${r['mae']:>8,.0f}  MAPE {r['mape']:.2%}  median APE {r['median_ape']:.2%}  bias ${r['bias']:>8,.0f}")
        print("random split valuer RMSE", round(result["random_split"]["valuer"]["rmse"]),
              "| 80% interval coverage on last fold", round(result["interval_80"]["coverage_on_last_fold"], 3))
    return result, oot
