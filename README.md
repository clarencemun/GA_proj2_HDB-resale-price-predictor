# HDB resale valuer for families

What is a resale flat worth, and does it cost more to live within reach of a popular primary school?

![The app valuing a 4-room flat and listing nearby primary schools](reports/figures/app.png)

This started as a General Assembly Data Science Immersive group project and was later rebuilt from scratch.
The original notebooks, slides and Kaggle submission are kept in [`legacy/`](legacy/) for comparison.

## Findings

Based on 305,910 resale transactions from March 2012 to December 2026.

**1. Flats just inside the 1 km line of a popular school do not sell for more.**
Singapore citizens living within 1 km of an oversubscribed primary school get priority at P1 registration.
Comparing 78,313 sales within 300 m either side of that line, around the same school, flats inside sold for
−0.9% (95% interval −3.0% to +1.4%). The result holds for narrower and wider windows and for the top 10% of
schools only, and fake lines at 700 m and 1,300 m look the same. A premium above about 2.5% is ruled out;
a small one is not.

![Price against distance to the nearest popular school](reports/figures/school_boundary.png)

**2. A flat can be valued to within about 3% from public information.**
Scored on the six months after each of four training cut-offs (41,769 sales in 2025 and 2026 that the
model had not seen):

| Method | Typical error | Mean abs. error | Within 10% of sale price |
|---|---|---|---|
| Town median per sqm, by hand | 7.6% | $73,484 | 61% |
| Hedonic regression | 5.3% | $42,364 | 78% |
| **Valuer** (this project) | **3.1%** | **$25,536** | **94%** |

The 80% range shown in the app covered 77% of sales in the test period it was not calibrated on.
On a random split, the original project's yardstick, the Valuer's RMSE is $26,768. The original scored
about $53,000 on 2012 to 2021 data, when prices were roughly a third lower.

**3. The market level matters more than any single feature.**
Like-for-like prices fell 12% from 2013 to 2018 and then rose 60%. A model that ignores the sale date,
as the original did, cannot be right across that range.

![Quality-adjusted price index](reports/figures/price_index.png)

Full tables and method notes are in [`notebooks/findings.ipynb`](notebooks/findings.ipynb).

## Limits

- **Blocks first sold after 2021 are missing.** Coordinates and amenity distances come from a 2021
  extract, so 680 newer blocks (18% of sales in the last 12 months) are excluded from training and
  cannot be valued in the app. `make geocode` adds them, and needs a OneMap account token
  (`ONEMAP_TOKEN`); it has not been run yet. Blocks added this way have coordinates, MRT and school
  distances, but no mall, hawker or building attributes.
- Block surroundings (MRT, malls, hawker centres) are as of 2021. Stations opened since are not reflected.
- School popularity is one 2021 snapshot of total applications per vacancy. It is not Phase 2C balloting
  by distance band, and it is applied to sales from 2012 to 2026.
- Distances are straight-line from block to school map point. MOE measures from the school boundary,
  which blurs the 1 km line and pulls any true premium towards zero.
- The 177 schools are those that are the nearest primary school to at least one HDB block. Several
  sought-after schools in private-housing areas are missing, and five schools that closed or merged
  before 2021 have no demand figure.
- The model cannot see renovation, facing or view.
- The test periods (2025 and 2026) were a flat market. Refreshing the market index monthly made no
  difference there; in a fast-moving market an index frozen at the training cut-off would go stale.
- Sales before 2017 come from a sample of the register (the General Assembly extract). Its second file
  was issued as a Kaggle test set without prices but still contains price per square foot, so its rows
  are used as ordinary transactions.

## How it works

```
data/raw/            General Assembly extract (2012-03 to 2021-04, with coordinates), the data.gov.sg
                     resale register (2017-01 onwards) and the 2021 P1 ballot figures
src/hdb_resale/
  fetch.py           downloads the current resale register from data.gov.sg
  geocode.py         OneMap coordinates for blocks newer than the 2021 extract
  ingest.py          raw files -> transactions, blocks, schools
  schools.py         exact school-name matching; schools within 1 km and 2 km of each block
  features.py        joins block attributes; remaining lease at the date of sale
  model.py           HedonicIndex (market level by month) and Valuer (boosted trees on value relative to market)
  backtest.py        out-of-time evaluation and the 80% range
  premium.py         school premium: hedonic, boundary, robustness and placebo regressions
  figures.py         report figures
  train.py           runs all of the above and saves models/valuer.joblib
app/streamlit_app.py the app; uses the same package and the saved model
tests/               unit tests, data checks and an app smoke test
```

The Valuer is two models. A log-linear regression with month effects gives a quality-adjusted price index.
Gradient-boosted trees then predict each flat's value relative to that index, with no time feature, because
trees cannot extrapolate a trend. A valuation is the tree prediction multiplied by the index for the
valuation month.

## Run it

```bash
pip install -e ".[dev]"
```

```bash
make fetch      # optional: pull the latest resale register from data.gov.sg
```

```bash
make geocode    # optional: locate blocks first sold after 2021 (set ONEMAP_TOKEN first)
```

```bash
make train      # build tables, evaluate, analyse the premium, save the model (about 3 minutes)
```

```bash
make figures notebook
```

```bash
make app        # streamlit run app/streamlit_app.py
```

```bash
make test
```

The processed tables and the trained model are committed, so the app runs without retraining.
Dependencies are pinned because the saved model is only guaranteed to load on the versions that wrote it.

## What changed from the original

| Original | Now |
|---|---|
| Data ended April 2021 | Live register from data.gov.sg, refreshed with one command |
| Sale date dropped from the model | Market index by month, applied at valuation time |
| Ridge regression, mean error 9.5% on a random split | Index × boosted trees, mean error 4.0% out of time |
| Scored on a random split only | Scored on the six months after each training cut-off |
| School "tier" of the single nearest school, fuzzy name matching | Schools within the 1 km and 2 km priority bands, exact matching that fails loudly |
| School effect assumed | School effect tested, and found to be near zero |
| Flat age fixed at its 2021 value | Remaining lease at the date of sale |
| Feature code copy-pasted between train and test notebooks | One package used by training, evaluation and the app |
| App used a separate untracked model and multiplied its output by 2.5 | App loads the evaluated model and shows a range |

## Credits

Original project by the General Assembly DSI project team. Transaction data: HDB resale register from
data.gov.sg (Singapore Open Data Licence), and the General Assembly extract for earlier years and
locations. P1 registration figures: Ministry of Education, 2021 exercise.
