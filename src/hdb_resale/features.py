"""Assemble the modelling frame from the tidy tables."""
import pandas as pd

from . import config


def load_tables():
    return (pd.read_parquet(config.TRANSACTIONS), pd.read_parquet(config.BLOCKS),
            pd.read_csv(config.SCHOOLS))


def remaining_lease(month: pd.Series, lease_commence_year: pd.Series) -> pd.Series:
    """Years of lease left at the time of sale (not at a fixed reference year)."""
    sale = month.dt.year + (month.dt.month - 1) / 12
    return config.LEASE_YEARS - (sale - lease_commence_year)


def add_features(transactions: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """Join block attributes onto transactions and derive sale-time features."""
    block_cols = [c for c in blocks.columns if c not in ("town", "lease_commence_year")]
    df = transactions.merge(blocks[block_cols], on=["block", "street_name"], how="left", validate="m:1")
    if df["lat"].isna().any():
        raise ValueError(f"{int(df['lat'].isna().sum())} transactions have no matching block")
    df["remaining_lease"] = remaining_lease(df["month"], df["lease_commence_year"])
    for c in config.CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def model_frame() -> pd.DataFrame:
    transactions, blocks, _ = load_tables()
    return add_features(transactions, blocks)
