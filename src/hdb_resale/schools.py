"""Primary schools: locations, 2021 P1 demand, and per-block proximity features."""
import re

import numpy as np
import pandas as pd

from . import config
from .geo import distance_matrix_m

# Names in the transaction data that normalisation alone cannot map to the
# ballot list. The two CHIJ entries were disambiguated by their coordinates.
MANUAL_BALLOT_NAME = {
    "CHIJ": "chij kellock",
    "CHIJ Primary": "chij toa payoh",
}
# Schools that existed during the sale period but had merged or closed by the
# 2021 exercise, so they have no ballot record.
NO_BALLOT_EXPECTED = {
    "Eunos Primary School", "Guangyang Primary School", "Juying Primary School",
    "Pioneer Primary School", "Stamford Primary School",
}


def normalise_name(name: str) -> str:
    """Reduce a school name to a comparable key ("Saint Hilda's Primary School" -> "st hildas")."""
    s = name.lower().replace("’", "").replace("'", "")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\bsaint\b", "st", s)
    s = re.sub(r"\b(primary school|primary|school)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_ballot(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or config.RAW / "p1_ballot_2021.csv")
    df.columns = df.columns.str.lower()
    df["key"] = df["school"].map(normalise_name)
    df["ratio"] = df["applications"] / df["vacancies"]
    if df["key"].duplicated().any():
        raise ValueError("ballot school names are not unique after normalisation")
    return df[["key", "vacancies", "applications", "ratio"]]


def build_schools(school_points: pd.DataFrame, ballot: pd.DataFrame,
                  top_share: float = config.POPULAR_TOP_SHARE) -> pd.DataFrame:
    """Attach ballot demand to school locations by exact normalised name.

    Matching is exact on purpose: a school either matches, is on the known
    no-ballot list, or raises. Nothing is guessed.
    """
    s = school_points.copy()
    s["key"] = s["school"].map(lambda n: MANUAL_BALLOT_NAME.get(n, normalise_name(n)))
    s = s.merge(ballot, on="key", how="left")
    unmatched = set(s.loc[s["ratio"].isna(), "school"]) - NO_BALLOT_EXPECTED
    if unmatched:
        raise ValueError(f"schools without a ballot match: {sorted(unmatched)}")
    threshold = ballot["ratio"].quantile(1 - top_share)
    s["popular"] = s["ratio"] >= threshold
    s.attrs["popular_threshold"] = float(threshold)
    return s.drop(columns="key").sort_values("school").reset_index(drop=True)


def school_features(blocks: pd.DataFrame, schools: pd.DataFrame) -> pd.DataFrame:
    """Proximity features for each block, aligned to `blocks.index`."""
    d = distance_matrix_m(blocks["lat"], blocks["lon"], schools["lat"], schools["lon"])
    near, far = config.SCHOOL_BANDS_M
    popular = schools["popular"].to_numpy()
    ratio = schools["ratio"].fillna(0).to_numpy()
    in_1km = d <= near
    d_popular = np.where(popular[None, :], d, np.inf)
    return pd.DataFrame({
        "nearest_sch_dist": d.min(axis=1),
        "schools_1km": in_1km.sum(axis=1),
        "schools_2km": (d <= far).sum(axis=1),
        "popular_1km": (in_1km & popular).any(axis=1).astype(int),
        "popular_1_2km": ((d > near) & (d <= far) & popular).any(axis=1).astype(int),
        "best_ratio_1km": np.where(in_1km, ratio[None, :], 0).max(axis=1),
        "nearest_popular_dist": d_popular.min(axis=1),
        "nearest_popular_school": schools["school"].to_numpy()[d_popular.argmin(axis=1)],
    }, index=blocks.index)


def schools_near(lat: float, lon: float, schools: pd.DataFrame, within_m: float = 2000) -> pd.DataFrame:
    """Schools within `within_m` of a point, nearest first (used by the app)."""
    d = distance_matrix_m([lat], [lon], schools["lat"], schools["lon"])[0]
    out = schools.assign(distance_m=d)
    return out[out["distance_m"] <= within_m].sort_values("distance_m").reset_index(drop=True)
