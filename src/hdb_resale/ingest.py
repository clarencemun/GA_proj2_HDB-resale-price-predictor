"""Turn the raw files into three tidy tables.

Sales before 2017 come from the General Assembly extract (a sample of the
register, 2012-03 onwards). Sales from 2017 come from the complete data.gov.sg
register when it has been fetched, otherwise from the extract. Block and
school locations always come from the extract, which is the only source here
with coordinates and amenity distances, so they describe 2021.

transactions  one row per resale (what was sold, when, for how much)
blocks        one row per HDB block (where it is and what is around it)
schools       one row per primary school (location and 2021 P1 demand)
"""
import json

import pandas as pd

from . import config, locate
from .geo import distance_matrix_m, haversine_m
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


DATAGOV_START = pd.Timestamp("2017-01-01")
DATAGOV_ID_BASE = 10_000_000  # the register has no ids; keep them clear of the extract's


def read_datagov() -> pd.DataFrame:
    d = pd.read_csv(config.DATAGOV_RESALE, dtype={"block": str})
    storey = d["storey_range"].str.extract(r"(\d+) TO (\d+)").astype(float)
    t = pd.DataFrame({
        "id": DATAGOV_ID_BASE + d.index,
        "month": pd.to_datetime(d["month"], format="%Y-%m"),
        "town": d["town"],
        "flat_type": d["flat_type"],
        "flat_model": d["flat_model"],
        "block": d["block"],
        "street_name": d["street_name"],
        "storey_mid": storey.mean(axis=1),
        "floor_area_sqm": d["floor_area_sqm"].astype(float),
        "lease_commence_year": d["lease_commence_date"].astype(int),
        "resale_price": d["resale_price"].astype(float),
    })
    return t[t["month"] >= DATAGOV_START]


def combine(extract: pd.DataFrame, register: pd.DataFrame, blocks: pd.DataFrame):
    """Extract before 2017, register from 2017, keeping only sales in blocks
    whose location is known. Returns the transactions and a coverage summary."""
    known = pd.MultiIndex.from_frame(blocks[["block", "street_name"]])
    located = pd.MultiIndex.from_frame(register[["block", "street_name"]]).isin(known)
    last_year = register["month"] > register["month"].max() - pd.DateOffset(months=12)
    coverage = {
        "register_sales": int(len(register)),
        "register_sales_located": int(located.sum()),
        "blocks_without_location": int(register.loc[~located, ["block", "street_name"]].drop_duplicates().shape[0]),
        "share_located_last_12_months": float(located[last_year].mean()),
    }
    both = pd.concat([extract[extract["month"] < DATAGOV_START], register[located]], ignore_index=True)
    return both.sort_values(["month", "id"]).reset_index(drop=True), coverage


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
    return b.reset_index().assign(source="extract")


def read_buildings() -> pd.DataFrame:
    return pd.read_csv(config.DATAGOV_BUILDINGS, dtype={"block": str, "postal_code": str})


def read_property_info() -> pd.DataFrame:
    p = pd.read_csv(config.DATAGOV_PROPERTY, dtype={"blk_no": str})
    return p.rename(columns={"blk_no": "block", "street": "street_name"})


def make_new_blocks(raw: pd.DataFrame, register: pd.DataFrame, known: pd.DataFrame,
                    buildings: pd.DataFrame, property_info: pd.DataFrame) -> pd.DataFrame:
    """Blocks in the register that the extract does not cover."""
    in_register = register[["block", "street_name"]].drop_duplicates()
    is_known = pd.MultiIndex.from_frame(in_register).isin(pd.MultiIndex.from_frame(known[["block", "street_name"]]))
    b = locate.locate(in_register[~is_known], known, buildings, property_info)

    sales = register.merge(b[["block", "street_name"]], on=["block", "street_name"])
    b = b.merge(sales.groupby(["block", "street_name"]).agg(
        town=("town", "first"), lease_commence_year=("lease_commence_year", "min")).reset_index(),
        on=["block", "street_name"])

    info = property_info.drop_duplicates(["block", "street_name"])
    rental = info[["1room_rental", "2room_rental", "3room_rental", "other_room_rental"]].sum(axis=1)
    info = info.assign(has_rental_units=(rental > 0).astype(int))
    for c in YES_NO:
        info[c] = (info[c] == "Y").astype(int)
    b = b.merge(info[["block", "street_name", "max_floor_lvl", "year_completed", "total_dwelling_units",
                      "has_rental_units", *YES_NO]], on=["block", "street_name"], how="left")

    stations = raw.groupby("mrt_name")[["mrt_latitude", "mrt_longitude", "mrt_interchange", "bus_interchange"]].first()
    d = distance_matrix_m(b["lat"], b["lon"], stations["mrt_latitude"], stations["mrt_longitude"])
    nearest = stations.iloc[d.argmin(axis=1)]
    b["mrt_dist"] = d.min(axis=1)
    b["mrt_name"] = nearest.index.to_numpy()
    b["mrt_interchange"] = nearest["mrt_interchange"].to_numpy()
    b["bus_interchange"] = nearest["bus_interchange"].to_numpy()
    b["cbd_dist_km"] = haversine_m(b["lat"], b["lon"], *config.CBD) / 1000
    return b.assign(source="datagov")


def make_school_points(raw: pd.DataFrame) -> pd.DataFrame:
    """Every school that is the nearest primary school to at least one block."""
    pts = raw.groupby("pri_sch_name")[["pri_sch_latitude", "pri_sch_longitude"]].median()
    return pts.rename(columns={"pri_sch_latitude": "lat", "pri_sch_longitude": "lon"}) \
              .rename_axis("school").reset_index()


def build(verbose: bool = True):
    raw = read_raw()
    transactions = make_transactions(raw)
    blocks = make_blocks(raw)
    register = read_datagov() if config.DATAGOV_RESALE.exists() else None
    if register is not None and config.DATAGOV_BUILDINGS.exists() and config.DATAGOV_PROPERTY.exists():
        new = make_new_blocks(raw, register, blocks, read_buildings(), read_property_info())
        blocks = pd.concat([blocks, new], ignore_index=True)
    schools = build_schools(make_school_points(raw), load_ballot())
    blocks = pd.concat([blocks, school_features(blocks, schools)], axis=1)
    coverage = None
    if register is not None:
        transactions, coverage = combine(transactions, register, blocks)

    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    transactions.to_parquet(config.TRANSACTIONS, index=False)
    blocks.to_parquet(config.BLOCKS, index=False)
    schools.to_csv(config.SCHOOLS, index=False)
    config.REPORTS.mkdir(exist_ok=True)
    config.COVERAGE_FILE.write_text(json.dumps(coverage, indent=2))
    if verbose:
        if coverage:
            print(f"register     {coverage['register_sales_located']:,} of {coverage['register_sales']:,} sales since 2017 "
                  f"are in a block with a known location ({coverage['share_located_last_12_months']:.0%} of the last 12 months)")
        print(f"transactions {len(transactions):,}  ({transactions['month'].min():%Y-%m} to {transactions['month'].max():%Y-%m})")
        print(f"blocks       {len(blocks):,}  ({int((blocks['source'] == 'datagov').sum())} added from HDB open data)")
        print(f"schools      {len(schools):,}  ({int(schools['popular'].sum())} popular, "
              f"ratio >= {schools.attrs['popular_threshold']:.2f}; {int(schools['ratio'].isna().sum())} without ballot data)")
    return transactions, blocks, schools


if __name__ == "__main__":
    build()
