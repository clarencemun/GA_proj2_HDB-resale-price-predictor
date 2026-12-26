import numpy as np
import pandas as pd
import pytest

from hdb_resale import backtest, config, locate
from hdb_resale.features import add_features, remaining_lease
from hdb_resale.geo import distance_matrix_m, haversine_m
from hdb_resale.model import HedonicIndex, Valuer, metrics
from hdb_resale.schools import build_schools, normalise_name, school_features

needs_data = pytest.mark.skipif(not config.TRANSACTIONS.exists(), reason="run `python -m hdb_resale.ingest` first")


def test_haversine_one_degree_of_latitude():
    assert haversine_m(1.0, 103.8, 2.0, 103.8) == pytest.approx(111_195, rel=1e-3)
    assert distance_matrix_m([1.3, 1.4], [103.8, 103.8], [1.3], [103.8]).shape == (2, 1)


@pytest.mark.parametrize("raw, key", [
    ("Saint Hilda's Primary School", "st hildas"),
    ("*St. Hilda’s*", "st hildas"),
    ("Jurong West Primary School", "jurong west"),
    ("*Jurong*", "jurong"),
    ("CHIJ Our Lady of The Nativity", "chij our lady of the nativity"),
])
def test_school_names_normalise_without_fuzzy_matching(raw, key):
    assert normalise_name(raw) == key


def test_unmatched_school_raises_instead_of_guessing():
    points = pd.DataFrame({"school": ["Nowhere Primary School"], "lat": [1.3], "lon": [103.8]})
    ballot = pd.DataFrame({"key": ["somewhere"], "vacancies": [100], "applications": [150], "ratio": [1.5]})
    with pytest.raises(ValueError, match="Nowhere"):
        build_schools(points, ballot)


def test_school_features_respect_the_1km_and_2km_bands():
    blocks = pd.DataFrame({"lat": [1.3000], "lon": [103.8000]})
    schools = pd.DataFrame({
        "school": ["near popular", "mid ordinary", "far popular"],
        "lat": [1.3050, 1.3130, 1.3300], "lon": [103.8] * 3,   # ~556 m, ~1,446 m, ~3,336 m
        "ratio": [1.6, 0.9, 1.9], "popular": [True, False, True],
    })
    f = school_features(blocks, schools).iloc[0]
    assert (f["schools_1km"], f["schools_2km"], f["popular_1km"], f["popular_1_2km"]) == (1, 2, 1, 0)
    assert f["best_ratio_1km"] == 1.6
    assert f["nearest_popular_school"] == "near popular"


def test_remaining_lease_is_measured_at_the_sale_date():
    months = pd.Series(pd.to_datetime(["2012-01-01", "2021-07-01"]))
    assert remaining_lease(months, pd.Series([2000, 2000])).tolist() == [87.0, 77.5]


def test_folds_never_train_on_the_future():
    df = pd.DataFrame({"month": pd.date_range("2015-01-01", "2021-04-01", freq="MS")})
    seen = []
    for cutoff, train, test in backtest.folds(df):
        assert df.loc[train, "month"].max() <= cutoff < df.loc[test, "month"].min()
        assert not (train & test).any()
        seen.append(df.loc[test, "month"])
    assert pd.concat(seen).is_unique and len(pd.concat(seen)) == backtest.N_FOLDS * backtest.FOLD_MONTHS


def test_metrics():
    m = metrics([100, 200], [110, 180])
    assert m["mae"] == 15 and m["bias"] == -5 and m["mape"] == pytest.approx(0.10)


@pytest.fixture(scope="module")
def sample():
    df = add_features(pd.read_parquet(config.TRANSACTIONS), pd.read_parquet(config.BLOCKS))
    return df.sample(6000, random_state=0).sort_values("month")


@needs_data
def test_every_transaction_has_a_block_and_valid_features(sample):
    full = sample[sample["source"] == "extract"]
    assert full[[c for c in config.FEATURES if c != "mall_dist"]].notna().all().all()
    always = ["lat", "lon", "cbd_dist_km", "mrt_dist", "max_floor_lvl", "remaining_lease", *config.SCHOOL_FEATURES]
    assert sample[always].notna().all().all()
    assert sample["remaining_lease"].between(30, 99).all()


@needs_data
def test_index_uses_last_known_level_for_future_months(sample):
    idx = HedonicIndex().fit(sample)
    assert idx.index_.iloc[0] == pytest.approx(100)
    future = idx.level([sample["month"].max() + pd.DateOffset(years=3)])[0]
    assert future == pytest.approx(idx.index_.iloc[-1])


@needs_data
def test_valuation_scales_with_the_market_index(sample):
    valuer = Valuer(n_estimators=50).fit(sample)
    rows = sample.head(20)
    base = valuer.predict(rows, index_level=np.full(len(rows), 100.0))
    assert valuer.predict(rows, index_level=np.full(len(rows), 110.0)) == pytest.approx(base * 1.1)
    assert metrics(rows["resale_price"], valuer.predict(rows))["mape"] < 0.15


def _toy_buildings():
    return pd.DataFrame({
        "block": ["1", "2", "3", "10", "11", "12", "50"],
        "street_code": ["OLD01", "OLD01", "OLD01", "NEW01", "NEW01", "NEW01", "OTH01"],
        "postal_code": ["000001", "000002", "000003", "000010", "000011", "000012", "000050"],
        "lat": [1.30, 1.301, 1.302, 1.40, 1.401, 1.402, 1.35], "lon": [103.8] * 7,
    })


def test_new_blocks_are_placed_through_street_codes():
    known = pd.DataFrame({"block": ["1", "2"], "street_name": ["OLD RD", "OLD RD"], "postal": ["1", "2"]})
    info = pd.DataFrame({"block": ["1", "2", "3", "10", "11", "12"], "street_name": ["OLD RD"] * 3 + ["NEW DR"] * 3})
    new = pd.DataFrame({"block": ["3", "11", "99"], "street_name": ["OLD RD", "NEW DR", "NEW DR"]})
    out = locate.locate(new, known, _toy_buildings(), info).set_index("block")
    assert out.loc["3", "lat"] == 1.302          # known street: code learned from postal codes
    assert out.loc["11", "lat"] == 1.401         # new street: code matched on its set of block numbers
    assert "99" not in out.index                 # no outline for this block, so it is left out


def test_a_new_street_is_not_matched_on_partial_overlap():
    street_blocks = pd.Series({"NEW DR": {"10", "11", "12", "13", "14"}})
    code_blocks = pd.Series({"NEW01": {"10", "11", "12"}, "OTH01": {"50"}})
    assert locate.match_new_streets(["NEW DR"], street_blocks, code_blocks) == {}
