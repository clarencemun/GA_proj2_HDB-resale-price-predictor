"""Do buyers pay more for a flat within 1 km of a popular primary school?

Two estimates, because each has a different weakness.

1. Hedonic: all sales, log price on flat and location controls plus school
   proximity. Uses all the data, but popular schools sit in desirable
   neighbourhoods, so the coefficient mixes school access with everything
   else about the area that the controls miss.
2. Boundary: only flats 1 km +/- a bandwidth from their nearest popular
   school, compared within the same school's catchment. Flats 950 m and
   1,050 m from the same school share a neighbourhood but fall on opposite
   sides of the P1 priority line, so a jump in price at the line is evidence
   of a premium for priority itself.

Standard errors are clustered (by block for 1, by school for 2).
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from . import config
from .geo import distance_matrix_m
from .schools import load_ballot, school_features

# Some flat models exist in only one flat type, so a few control dummies are
# collinear. That does not affect the school coefficients reported here.
warnings.filterwarnings("ignore", message="The design matrix is rank-deficient")

CONTROLS = ("C(month_key) + C(flat_type) + C(flat_model) + np.log(floor_area_sqm) + storey_mid"
            " + remaining_lease + I(remaining_lease ** 2) + cbd_dist_km + np.log1p(mrt_dist)"
            " + np.log1p(hawker_dist) + max_floor_lvl")
CUTOFF_M = 1000


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    # Blocks newer than the 2021 extract lack some controls, so the premium
    # analysis uses only blocks with the full set of attributes.
    d = df.dropna(subset=["hawker_dist", "max_floor_lvl", "mrt_dist"]).copy()
    if "source" in d:
        d = d[d["source"] == "extract"]
    d["month_key"] = d["month"].dt.strftime("%Y-%m")
    d["log_price"] = np.log(d["resale_price"])
    d["block_id"] = (d["block"] + " " + d["street_name"]).astype("category").cat.codes
    for c in ("town", "flat_type", "flat_model"):
        d[c] = d[c].astype(str)
    return d


def _row(fit, term: str, label: str, n: int, clusters: int) -> dict:
    b, se = fit.params[term], fit.bse[term]
    return {"spec": label, "n": int(n), "clusters": int(clusters),
            "premium_pct": float(100 * (np.exp(b) - 1)),
            "ci_low_pct": float(100 * (np.exp(b - 1.96 * se) - 1)),
            "ci_high_pct": float(100 * (np.exp(b + 1.96 * se) - 1)),
            "p_value": float(fit.pvalues[term])}


def hedonic(df: pd.DataFrame) -> list[dict]:
    d = _prep(df)
    fit = smf.ols(f"log_price ~ popular_1km + popular_1_2km + schools_1km + C(town) + {CONTROLS}", d) \
             .fit(cov_type="cluster", cov_kwds={"groups": d["block_id"]})
    n, g = len(d), d["block_id"].nunique()
    return [
        _row(fit, "popular_1km", "Popular school within 1 km", n, g),
        _row(fit, "popular_1_2km", "Popular school 1-2 km away", n, g),
        _row(fit, "schools_1km", "Each additional school of any kind within 1 km", n, g),
    ]


def boundary(df: pd.DataFrame, bandwidth_m: float = 300, cutoff_m: float = CUTOFF_M,
             dist_col: str = "nearest_popular_dist", school_col: str = "nearest_popular_school",
             label: str | None = None) -> dict:
    d = _prep(df)
    d = d[(d[dist_col] - cutoff_m).abs() <= bandwidth_m].copy()
    d["inside"] = (d[dist_col] <= cutoff_m).astype(int)
    d["run"] = (d[dist_col] - cutoff_m) / 1000
    d["school_fe"] = d[school_col].astype(str)
    fit = smf.ols(f"log_price ~ inside + run + inside:run + C(school_fe) + {CONTROLS}", d) \
             .fit(cov_type="cluster", cov_kwds={"groups": d["school_fe"].astype("category").cat.codes})
    return _row(fit, "inside", label or f"Inside {cutoff_m:.0f} m, +/-{bandwidth_m:.0f} m window",
                len(d), d["school_fe"].nunique())


def add_nearest_ordinary(df: pd.DataFrame, blocks: pd.DataFrame, schools: pd.DataFrame) -> pd.DataFrame:
    """Distance to the nearest school that is not popular, for the placebo test."""
    ordinary = schools[~schools["popular"]].reset_index(drop=True)
    dist = distance_matrix_m(blocks["lat"], blocks["lon"], ordinary["lat"], ordinary["lon"])
    extra = blocks[["block", "street_name"]].assign(
        nearest_ordinary_dist=dist.min(axis=1),
        nearest_ordinary_school=ordinary["school"].to_numpy()[dist.argmin(axis=1)])
    return df.merge(extra, on=["block", "street_name"], how="left")


def stricter_definition(df: pd.DataFrame, blocks: pd.DataFrame, schools: pd.DataFrame,
                        top_share: float = 0.10) -> pd.DataFrame:
    """Recompute distance to the nearest popular school under a stricter cut."""
    threshold = load_ballot()["ratio"].quantile(1 - top_share)
    strict = schools.assign(popular=schools["ratio"] >= threshold)
    feats = school_features(blocks, strict)[["nearest_popular_dist", "nearest_popular_school"]]
    extra = pd.concat([blocks[["block", "street_name"]], feats], axis=1)
    return df.drop(columns=["nearest_popular_dist", "nearest_popular_school"]) \
             .merge(extra, on=["block", "street_name"], how="left")


def run(df: pd.DataFrame, blocks: pd.DataFrame, schools: pd.DataFrame, verbose: bool = True) -> dict:
    with_ordinary = add_nearest_ordinary(df, blocks, schools)
    result = {
        "popular_share": config.POPULAR_TOP_SHARE,
        "hedonic": hedonic(df),
        "boundary": [boundary(df, bw) for bw in (200, 300, 500)],
        "robustness": [
            boundary(stricter_definition(df, blocks, schools), 300,
                     label="Inside 1000 m, +/-300 m, top 10% of schools only"),
        ],
        "placebo": [
            boundary(df, 200, cutoff_m=700, label="Fake line at 700 m (popular schools)"),
            boundary(df, 200, cutoff_m=1300, label="Fake line at 1,300 m (popular schools)"),
            boundary(with_ordinary, 300, dist_col="nearest_ordinary_dist", school_col="nearest_ordinary_school",
                     label="Real 1 km line, schools that are not popular"),
        ],
    }
    if verbose:
        for section in ("hedonic", "boundary", "robustness", "placebo"):
            rows = result[section]
            print(section)
            for r in rows:
                print(f"  {r['spec']:<62} {r['premium_pct']:+.2f}%  [{r['ci_low_pct']:+.2f}, {r['ci_high_pct']:+.2f}]"
                      f"  p={r['p_value']:.3f}  n={r['n']:,}  clusters={r['clusters']}")
    return result


def boundary_bins(df: pd.DataFrame, half_width_m: float = 500, bin_m: float = 50) -> pd.DataFrame:
    """Average price, net of flat and location controls and of the school's own
    catchment, in distance bins either side of the 1 km line (for plotting)."""
    d = _prep(df)
    d = d[(d["nearest_popular_dist"] - CUTOFF_M).abs() < half_width_m].copy()
    d["school_fe"] = d["nearest_popular_school"].astype(str)
    d["resid"] = smf.ols(f"log_price ~ C(school_fe) + {CONTROLS}", d).fit().resid
    d["bin"] = (np.floor(d["nearest_popular_dist"] / bin_m) * bin_m + bin_m / 2).astype(int)
    g = d.groupby("bin")["resid"].agg(["mean", "sem", "size"]).reset_index()
    g["pct"] = 100 * (np.exp(g["mean"]) - 1)
    g["low"] = 100 * (np.exp(g["mean"] - 1.96 * g["sem"]) - 1)
    g["high"] = 100 * (np.exp(g["mean"] + 1.96 * g["sem"]) - 1)
    return g
