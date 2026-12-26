"""Build the tables, evaluate, analyse the school premium, and fit the final model.

    python -m hdb_resale.train            # everything
    python -m hdb_resale.train --quick    # skip evaluation, just refit the model
"""
import argparse
import json
from importlib.metadata import version

import joblib

from . import backtest, config, ingest, premium
from .features import add_features
from .model import Valuer


def main(quick: bool = False):
    transactions, blocks, schools = ingest.build()
    df = add_features(transactions, blocks)
    config.REPORTS.mkdir(exist_ok=True)
    config.MODELS.mkdir(exist_ok=True)

    interval = None
    if not quick:
        print("\nOut-of-time evaluation")
        result, oot = backtest.run(df)
        oot.to_parquet(config.REPORTS / "backtest_predictions.parquet", index=False)
        config.METRICS_FILE.write_text(json.dumps(result, indent=2))
        interval = result["interval_80"]
        print("\nSchool premium")
        config.PREMIUM_FILE.write_text(json.dumps(premium.run(df, blocks, schools), indent=2))
    elif config.METRICS_FILE.exists():
        interval = json.loads(config.METRICS_FILE.read_text())["interval_80"]

    valuer = Valuer().fit(df)
    joblib.dump({
        "valuer": valuer,
        "interval_80": interval,
        "versions": {p: version(p) for p in ("scikit-learn", "lightgbm", "pandas", "numpy")},
    }, config.MODEL_FILE, compress=3)
    print(f"\nSaved {config.MODEL_FILE.relative_to(config.ROOT)} "
          f"({config.MODEL_FILE.stat().st_size / 1e6:.1f} MB), trained on {valuer.n_train_:,} sales "
          f"to {valuer.trained_to_:%Y-%m}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
