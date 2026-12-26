"""Valuation model.

Prices move with the market, and tree models cannot extrapolate a trend, so
the model is split in two:

1. HedonicIndex: a log-linear regression with month fixed effects. The month
   effects are a quality-adjusted price index estimated from the data itself.
2. Valuer: gradient-boosted trees fitted to log(price) - log(index), i.e. to
   what a flat is worth relative to the market in its month. It has no time
   feature. A valuation is the tree prediction scaled by the index for the
   requested month; months after the last one seen use the last known level.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config

HEDONIC_CATEGORICAL = ["month_key", "town", "flat_type", "flat_model"]
HEDONIC_NUMERIC = ["log_area", "storey_mid", "remaining_lease", "remaining_lease_sq",
                   "cbd_dist_km", "log_mrt_dist"]


def _hedonic_inputs(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "month_key": df["month"].dt.strftime("%Y-%m"),
        "town": df["town"].astype(str),
        "flat_type": df["flat_type"].astype(str),
        "flat_model": df["flat_model"].astype(str),
        "log_area": np.log(df["floor_area_sqm"]),
        "storey_mid": df["storey_mid"],
        "remaining_lease": df["remaining_lease"],
        "remaining_lease_sq": df["remaining_lease"] ** 2,
        "cbd_dist_km": df["cbd_dist_km"],
        "log_mrt_dist": np.log1p(df["mrt_dist"]),
    }, index=df.index)


class HedonicIndex:
    """Log-linear hedonic regression; doubles as a transparent baseline model."""

    def fit(self, df: pd.DataFrame):
        X = _hedonic_inputs(df)
        self.last_month_ = df["month"].max()
        self.pipeline_ = make_pipeline(
            ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), HEDONIC_CATEGORICAL),
                ("num", StandardScaler(), HEDONIC_NUMERIC),
            ]),
            Ridge(alpha=1e-3),
        )
        self.pipeline_.fit(X, np.log(df["resale_price"]))
        names = self.pipeline_[0].get_feature_names_out()
        coef = pd.Series(self.pipeline_[-1].coef_, index=names)
        month_coef = coef[coef.index.str.startswith("cat__month_key_")]
        month_coef.index = pd.to_datetime(month_coef.index.str.replace("cat__month_key_", ""), format="%Y-%m")
        month_coef = month_coef.sort_index()
        # Index level, 100 in the first month.
        self.index_ = 100 * np.exp(month_coef - month_coef.iloc[0])
        return self

    def level(self, months) -> np.ndarray:
        """Index level for each month; months outside the fitted range use the nearest end."""
        months = pd.DatetimeIndex(pd.to_datetime(months))
        clipped = months.to_series().clip(self.index_.index[0], self.index_.index[-1])
        return self.index_.reindex(clipped.to_numpy()).ffill().to_numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = _hedonic_inputs(df)
        # A month the model has not seen is priced at the last month it has.
        X["month_key"] = df["month"].clip(upper=self.last_month_).dt.strftime("%Y-%m")
        return np.exp(self.pipeline_.predict(X))


class Valuer:
    """Market index x gradient-boosted relative value."""

    def __init__(self, features=None, **lgb_params):
        self.features = list(features or config.FEATURES)
        self.lgb_params = {
            "n_estimators": 900, "learning_rate": 0.06, "num_leaves": 63,
            "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.7, "random_state": 0, "verbose": -1, **lgb_params,
        }

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features].copy()
        for c, cats in self.categories_.items():
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        return X

    def fit(self, df: pd.DataFrame):
        self.hedonic_ = HedonicIndex().fit(df)
        self.categories_ = {c: sorted(df[c].astype(str).unique())
                            for c in self.features if c in config.CATEGORICAL}
        self.trained_from_, self.trained_to_ = df["month"].min(), df["month"].max()
        self.n_train_ = len(df)
        relative = np.log(df["resale_price"]) - np.log(self.hedonic_.level(df["month"]) / 100)
        self.booster_ = lgb.LGBMRegressor(**self.lgb_params).fit(self._X(df), relative)
        return self

    def predict(self, df: pd.DataFrame, index_level=None) -> np.ndarray:
        """Price for each row in its own `month`. Pass `index_level` to override
        the market level (used to test how much a fresher index helps)."""
        level = self.hedonic_.level(df["month"]) if index_level is None else np.asarray(index_level)
        return np.exp(self.booster_.predict(self._X(df))) * level / 100

    def importance(self) -> pd.Series:
        gain = self.booster_.booster_.feature_importance(importance_type="gain")
        return pd.Series(gain / gain.sum(), index=self.features).sort_values(ascending=False)


def metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    err = predicted - actual
    ape = np.abs(err) / actual
    return {
        "n": int(len(actual)),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mape": float(ape.mean()),
        "median_ape": float(np.median(ape)),
        "within_5pct": float((ape <= 0.05).mean()),
        "within_10pct": float((ape <= 0.10).mean()),
        "bias": float(err.mean()),
    }
