# HDB resale valuer for families

What is a resale flat worth, and does it cost more to live within reach of a popular primary school?

![The app valuing a 4-room flat and listing nearby primary schools](reports/figures/app.png)

This started as a General Assembly Data Science Immersive group project and was later rebuilt from scratch.
The original notebooks, slides and Kaggle submission are kept in [`legacy/`](legacy/) for comparison.

## Findings

**1. Flats just inside the 1 km line of a popular school do not sell for more.**
Singapore citizens living within 1 km of an oversubscribed primary school get priority at P1 registration.
Comparing 43,079 sales within 300 m either side of that line, around the same school, flats inside sold for
−1.0% (95% interval −3.2% to +1.4%). The result holds for narrower and wider windows and for the top 10% of
schools only, and fake lines at 700 m and 1,300 m look the same. A premium above about 3% is ruled out;
a small one is not.

![Price against distance to the nearest popular school](reports/figures/school_boundary.png)

**2. A flat can be valued to within about 4% from public information.**
Scored on the six months after each of four training cut-offs (43,257 sales the model had not seen):

| Method | Typical error | Mean abs. error | Within 10% of sale price |
|---|---|---|---|
| Town median per sqm, by hand | 9.7% | $62,045 | 51% |
| Hedonic regression | 6.7% | $38,161 | 68% |
| **Valuer** (this project) | **3.7%** | **$21,163** | **90%** |
| Valuer, market index refreshed monthly | 3.6% | $20,508 | 91% |

On a random split, for comparison with the original project's Kaggle score of about $53,000 RMSE,
the Valuer scores $23,818.

**3. The market level matters more than any single feature.**
Like-for-like prices fell 12% from 2013 to 2019 and then recovered. A model that ignores the sale date,
as the original did, is wrong by tens of thousands of dollars in opposite directions in different years.
A model whose market index is frozen at its training cut-off under-values by about 2% within six months
in a rising market.

![Quality-adjusted price index](reports/figures/price_index.png)

Full tables and method notes are in [`notebooks/findings.ipynb`](notebooks/findings.ipynb).

## Limits

- **The data ends in April 2021.** Estimates are at April 2021 price levels, not today's.
- School popularity is one 2021 snapshot of total applications per vacancy. It is not Phase 2C balloting
  by distance band, and it is applied to sales back to 2012.
- Distances are straight-line from block to school map point. MOE measures from the school boundary,
  which blurs the 1 km line and pulls any true premium towards zero.
- The 177 schools are those that are the nearest primary school to at least one HDB block. Several
  sought-after schools in private-housing areas are missing, and five schools that closed or merged
  before 2021 have no demand figure.
- The model cannot see renovation, facing or view.
- The second raw file was issued as a Kaggle test set with the price column removed, but it still
  contains price per square foot, so its 16,737 rows are used as ordinary transactions.

## How it works

```
data/raw/            two transaction extracts (2012-03 to 2021-04) and the 2021 P1 ballot figures
src/hdb_resale/
  ingest.py          raw CSVs -> transactions, blocks, schools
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
make train      # build tables, evaluate, analyse the premium, save the model (about 2 minutes)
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
| Sale date dropped from the model | Market index by month, applied at valuation time |
| Ridge regression, R² 0.86, RMSE about $53,000 | Index × boosted trees, RMSE about $24,000 on the same kind of split |
| Scored on a random split only | Scored on the six months after each training cut-off |
| School "tier" of the single nearest school, fuzzy name matching | Schools within the 1 km and 2 km priority bands, exact matching that fails loudly |
| School effect assumed | School effect tested, and found to be near zero |
| Flat age fixed at its 2021 value | Remaining lease at the date of sale |
| Feature code copy-pasted between train and test notebooks | One package used by training, evaluation and the app |
| App used a separate untracked model and multiplied its output by 2.5 | App loads the evaluated model and shows a range |

## Credits

Original project by the General Assembly DSI project team. Transaction data: HDB resale records as
packaged by General Assembly. P1 registration figures: Ministry of Education, 2021 exercise.
