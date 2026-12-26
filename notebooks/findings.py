# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # HDB resale prices and primary-school priority: findings
#
# This notebook is the narrative. All the logic lives in `src/hdb_resale`, and
# the numbers shown here are read from `reports/`, written by
# `python -m hdb_resale.train`.
#
# Two questions:
#
# 1. How accurately can a resale flat be valued from what is known before the sale?
# 2. Do buyers pay more for a flat inside the 1 km priority line of a popular primary school?

# %%
import json
import warnings

import numpy as np
import pandas as pd
from IPython.display import display

from hdb_resale import config, figures
from hdb_resale.features import load_tables, model_frame

warnings.filterwarnings("ignore")
pd.options.display.float_format = "{:,.2f}".format
transactions, blocks, schools = load_tables()
df = model_frame()
metrics = json.loads(config.METRICS_FILE.read_text())
premium = json.loads(config.PREMIUM_FILE.read_text())
print(f"{len(df):,} sales, {df['month'].min():%b %Y} to {df['month'].max():%b %Y}; "
      f"{len(blocks):,} blocks; {len(schools)} primary schools")

# %% [markdown]
# ## 1. The market moved, so the model has to know what month it is
#
# The index below is the month effect from a regression of log price on flat
# and location characteristics, so it tracks the price of a like-for-like flat
# rather than whatever mix happened to sell that month. A model with no notion
# of time (as in the original project) is wrong by this much, in different
# directions in different years.

# %%
figures.price_index(df);

# %% [markdown]
# ## 2. Valuation accuracy, tested the way the tool would be used
#
# Each model is trained up to a cut-off and scored on the following six
# months, for four cut-offs. Nothing from the test period is visible in training.

# %%
labels = {"baseline": "Town median per sqm (by hand)", "hedonic": "Hedonic regression",
          "valuer": "Valuer", "valuer_fresh_index": "Valuer, index refreshed monthly"}
table = pd.DataFrame(metrics["out_of_time"]).T.rename(index=labels)
table = table.assign(**{c: 100 * table[c] for c in ("mape", "median_ape", "within_5pct", "within_10pct")})
display(table[["mae", "median_ape", "mape", "within_10pct", "bias"]].rename(columns={
    "mae": "Mean abs. error ($)", "median_ape": "Typical error (%)", "mape": "Mean error (%)",
    "within_10pct": "Within 10% (%)", "bias": "Average over/under ($)"}))
figures.accuracy(metrics);

# %% [markdown]
# The Valuer is a gradient-boosted model of each flat's value relative to the
# market, multiplied by the market index. Because the index stops at the
# training cut-off, estimates drift low in a rising market. Refreshing only
# the index each month stops the drift without retraining the trees, which is
# the main argument for feeding the model current data.

# %%
figures.horizon(pd.read_parquet(config.REPORTS / "backtest_predictions.parquet"));

# %%
i = metrics["interval_80"]
print(f"80% range: estimate x {np.exp(i['low']):.3f} "
      f"to x {np.exp(i['high']):.3f}; "
      f"covered {i['coverage_on_last_fold']:.0%} of sales in the fold it was not set on")
print(f"For comparison with the original Kaggle-style score (random split): "
      f"RMSE ${metrics['random_split']['valuer']['rmse']:,.0f} against roughly $53,000 before")

# %% [markdown]
# ## 3. The school premium
#
# A school is called popular if its 2021 applications-per-vacancy ratio is in
# the top quarter. Singapore citizens living within 1 km get priority when a
# school is oversubscribed, so if families pay for that priority, prices should
# step up as you cross inside the 1 km line.

# %%
print(f"{int(schools['popular'].sum())} of {len(schools)} schools are popular "
      f"(ratio >= {schools.loc[schools['popular'], 'ratio'].min():.2f}); "
      f"{df['popular_1km'].mean():.0%} of sales had one within 1 km")
figures.school_boundary(df);

# %%
rows = [dict(test=section.title(), **r) for section in ("hedonic", "boundary", "robustness", "placebo")
        for r in premium[section]]
display(pd.DataFrame(rows).rename(columns={
    "test": "Test", "spec": "Comparison", "n": "Sales", "clusters": "Clusters", "premium_pct": "Premium (%)",
    "ci_low_pct": "95% low", "ci_high_pct": "95% high", "p_value": "p"}).set_index(["Test", "Comparison"]))

# %% [markdown]
# **Reading the table.** Comparing flats just inside and just outside the line
# of the same school, the estimated premium is close to zero at every window
# width, and the intervals rule out a premium above about 3%. The placebo lines
# behave the same way, as they should. The all-sales hedonic estimate is also
# near zero for "within 1 km"; its small positive effect for "1-2 km" is more
# likely unmeasured neighbourhood quality than school access, since priority
# is weaker there, not stronger.
#
# **What this does not show.**
#
# - Popularity is a single 2021 snapshot of total applications, not Phase 2C
#   balloting by distance band, and it is applied to sales back to 2012.
# - Distances run from the block to the school's map point. MOE measures from
#   the school boundary, which blurs the line by a few tens of metres and
#   pulls any true jump towards zero.
# - Schools that are never the nearest school to any HDB block are missing.
#   Several of the most sought-after schools sit in private-housing areas.
# - This is the HDB resale market only.
