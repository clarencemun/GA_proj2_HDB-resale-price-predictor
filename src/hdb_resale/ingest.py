"""Turn the raw General Assembly extract into three tidy tables.

transactions  one row per resale (what was sold, when, for how much)
blocks        one row per HDB block (where it is and what is around it)
schools       one row per primary school (location and 2021 P1 demand)
"""
import numpy as np
import pandas as pd

from . import config
from .geo import haversine_m
from .schools import build_schools, load_ballot, school_features

YES_NO = ["commercial", "market_hawker", "multistorey_carpark"]


def read_raw() -> pd.DataFrame:
    """Both raw files as one frame.

    The "test" file has no resale_price column but does carry price_per_sqft,
    and price = price_per_sqft * floor_area_sqft exactly, so its rows are
    ordinary transactions and are used as such.
    """
    train = pd.read_csv(config.RAW / "ga_train.csv", low_memory=False)
    test = pd.read_csv(config.RAW / "ga_test.csv", low_memory=False)
    test["resale_price"] = (test["price_per_sqft"] * test["floor_area_sqft"]).round(0)
    raw = pd.concat([train, test], ignore_index=True)
    if raw["id"].duplicated().any():
        raise ValueError("transaction ids overlap between the two raw files")
    return raw


def make_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({
        "id": raw["id"],
        "month": pd.to_datetime(raw["Tranc_YearMonth"], format="%Y-%m"),
        "town": raw["town"],
        "flat_type": raw["flat_type"],
        "flat_model": raw["flat_model"],
        "block": raw["block"].astype(str),
        "street_name": raw["street_name"],
        "storey_mid": raw["mid"].astype(float),
        "floor_area_sqm": raw["floor_area_sqm"].astype(float),
        "lease_commence_year": raw["lease_commence_date"].astype(int),
        "resale_price": raw["resale_price"].astype(float),
    })
    return t.sort_values(["month", "id"]).reset_index(drop=True)


def make_blocks(raw: pd.DataFrame) -> pd.DataFrame:
    """Per-block attributes. These are constant within a block in the raw data
    apart from rounding noise in the coordinates, so the first value is taken."""
    raw = raw.assign(block=raw["block"].astype(str))
    cols = {
        "postal": "postal", "Latitude": "lat", "Longitude": "lon", "town": "town",
        "max_floor_lvl": "max_floor_lvl", "year_completed": "year_completed",
        "total_dwelling_units": "total_dwelling_units",
        "Mall_Nearest_Distance": "mall_dist", "Mall_Within_1km": "malls_1km",
        "Hawker_Nearest_Distance": "hawker_dist", "Hawker_Within_1km": "hawkers_1km",
        "mrt_nearest_distance": "mrt_dist", "mrt_name": "mrt_name",
        "mrt_interchange": "mrt_interchange", "bus_interchange": "bus_interchange",
        "bus_stop_nearest_distance": "bus_stop_dist",
        "lease_commence_date": "lease_commence_year",
        **{c: c for c in YES_NO},
    }
    g = raw.groupby(["block", "street_name"], sort=True)
    b = g[list(cols)].first().rename(columns=cols)
    for c in YES_NO:
        b[c] = (b[c] == "Y").astype(int)
    # The raw "within" counts are blank, not zero, when nothing is in range.
    b[["malls_1km", "hawkers_1km"]] = b[["malls_1km", "hawkers_1km"]].fillna(0)
    rental = raw[["1room_rental", "2room_rental", "3room_rental", "other_room_rental"]].sum(axis=1)
    b["has_rental_units"] = (rental.groupby([raw["block"], raw["street_name"]]).max() > 0).astype(int)
    b["cbd_dist_km"] = haversine_m(b["lat"], b["lon"], *config.CBD) / 1000
    return b.reset_index()


def make_school_points(raw: pd.DataFrame) -> pd.DataFrame:
    """Every school that is the nearest primary school to at least one block."""
    pts = raw.groupby("pri_sch_name")[["pri_sch_latitude", "pri_sch_longitude"]].median()
    return pts.rename(columns={"pri_sch_latitude": "lat", "pri_sch_longitude": "lon"}) \
              .rename_axis("school").reset_index()


def build(verbose: bool = True):
    raw = read_raw()
    transactions = make_transactions(raw)
    blocks = make_blocks(raw)
    schools = build_schools(make_school_points(raw), load_ballot())
    blocks = pd.concat([blocks, school_features(blocks, schools)], axis=1)

    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    transactions.to_parquet(config.TRANSACTIONS, index=False)
    blocks.to_parquet(config.BLOCKS, index=False)
    schools.to_csv(config.SCHOOLS, index=False)
    if verbose:
        print(f"transactions {len(transactions):,}  ({transactions['month'].min():%Y-%m} to {transactions['month'].max():%Y-%m})")
        print(f"blocks       {len(blocks):,}  ({int(blocks['mall_dist'].isna().sum())} without a mall distance)")
        print(f"schools      {len(schools):,}  ({int(schools['popular'].sum())} popular, "
              f"ratio >= {schools.attrs['popular_threshold']:.2f}; {int(schools['ratio'].isna().sum())} without ballot data)")
    return transactions, blocks, schools


if __name__ == "__main__":
    build()
