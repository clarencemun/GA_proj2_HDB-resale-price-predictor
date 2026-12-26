"""HDB resale valuer for families.  Run:  streamlit run app/streamlit_app.py"""
import json
import math
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hdb_resale import config  # noqa: E402
from hdb_resale.features import remaining_lease  # noqa: E402
from hdb_resale.schools import schools_near  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"

st.set_page_config(page_title="HDB resale valuer", page_icon="🏠", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(config.MODEL_FILE)


@st.cache_data
def load_data():
    transactions = pd.read_parquet(config.TRANSACTIONS)
    blocks = pd.read_parquet(config.BLOCKS)
    blocks["label"] = blocks["block"] + " " + blocks["street_name"].str.title()
    schools = pd.read_csv(config.SCHOOLS)
    reports = {p.stem: json.loads(p.read_text()) for p in (config.METRICS_FILE, config.PREMIUM_FILE) if p.exists()}
    return transactions, blocks.sort_values(["street_name", "block"]).reset_index(drop=True), schools, reports


def money(x: float) -> str:
    return f"${x:,.0f}"


def short_money(x: float) -> str:
    return f"${x / 1e6:.2f}M" if x >= 1e6 else f"${x / 1e3:,.0f}K"


artifact = load_model()
valuer, interval = artifact["valuer"], artifact["interval_80"]
transactions, blocks, schools, reports = load_data()
as_of = valuer.trained_to_

st.title("HDB resale valuer for families")
st.caption(
    f"Estimates what a flat would sell for, and shows which primary schools it has P1 distance priority for. "
    f"Trained on {valuer.n_train_:,} resale transactions from {valuer.trained_from_:%B %Y} to {as_of:%B %Y}; "
    f"**estimates are at {as_of:%B %Y} market levels**, not today's."
)

# ---------------------------------------------------------------- inputs
left, right = st.columns([1, 2], gap="large")
with left:
    st.subheader("The flat")
    label = st.selectbox("Block and street", blocks["label"], index=None,
                         placeholder="Type a block number or street, e.g. 3B Upp Boon Keng")
    if label is None:
        st.info("Choose a block to get an estimate.")
        st.stop()
    block = blocks[blocks["label"] == label].iloc[0]
    history = transactions[(transactions["block"] == block["block"])
                           & (transactions["street_name"] == block["street_name"])]

    type_counts = history["flat_type"].value_counts()
    flat_type = st.selectbox("Flat type", type_counts.index.tolist(),
                             help="Flat types that have sold in this block, most common first.")
    same_type = history[history["flat_type"] == flat_type]
    flat_model = same_type["flat_model"].mode().iloc[0]
    lease_year = int(same_type["lease_commence_year"].mode().iloc[0])

    area = st.number_input("Floor area (sqm)", 30.0, 300.0, float(same_type["floor_area_sqm"].median()), 1.0)
    top = int(block["max_floor_lvl"])
    storey = st.slider("Storey", 1, top, min(top, int(same_type["storey_mid"].median())))
    st.caption(f"{flat_model} model · lease from {lease_year} · {top} storeys · "
               f"{block['town'].title()} · nearest MRT {block['mrt_name']} ({block['mrt_dist']:,.0f} m)")

row = pd.DataFrame([{
    **block.to_dict(), "month": as_of, "flat_type": flat_type, "flat_model": flat_model,
    "floor_area_sqm": area, "storey_mid": float(storey), "lease_commence_year": lease_year,
}])
row["remaining_lease"] = remaining_lease(row["month"], row["lease_commence_year"])
estimate = float(valuer.predict(row)[0])

# ---------------------------------------------------------------- estimate
with right:
    st.subheader("Estimate")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated resale price", money(round(estimate, -3)))
    if interval:
        lo, hi = estimate * math.exp(interval["low"]), estimate * math.exp(interval["high"])
        c2.metric("Likely range (8 in 10 sales)", f"{short_money(lo)} – {short_money(hi)}")
    c3.metric("Remaining lease", f"{row['remaining_lease'].iloc[0]:.0f} years")

    town_type = transactions[(transactions["town"] == block["town"]) & (transactions["flat_type"] == flat_type)]
    # Quarterly, because a single month of one flat type in one town is too few sales to be stable.
    town_line = town_type.groupby(town_type["month"].dt.to_period("Q").dt.start_time)["resale_price"] \
                         .median().rename_axis("month").reset_index().assign(series="Town median, same flat type")
    block_pts = same_type[["month", "resale_price", "floor_area_sqm", "storey_mid"]] \
        .assign(series="Sales in this block")
    est_pt = pd.DataFrame({"month": [as_of], "resale_price": [estimate], "series": ["This estimate"]})
    names = [town_line["series"].iloc[0], "Sales in this block", "This estimate"]
    colour = alt.Color("series:N", title=None, scale=alt.Scale(domain=names, range=[GREY, BLUE, ORANGE]),
                       legend=alt.Legend(orient="top", labelLimit=0))
    x = alt.X("month:T", title=None)
    y = alt.Y("resale_price:Q", title="Resale price", axis=alt.Axis(format="$,.0f"), scale=alt.Scale(zero=False))
    chart = alt.layer(
        alt.Chart(town_line).mark_line(strokeWidth=2).encode(
            x, y, colour, tooltip=[alt.Tooltip("month:T", format="%b %Y", title="Quarter from"),
                                   alt.Tooltip("resale_price:Q", format="$,.0f", title="Town median")]),
        alt.Chart(block_pts).mark_circle(size=70, stroke="white", strokeWidth=2, opacity=1).encode(
            x, y, colour, tooltip=[alt.Tooltip("month:T", format="%b %Y"),
                                   alt.Tooltip("resale_price:Q", format="$,.0f", title="Sold for"),
                                   alt.Tooltip("floor_area_sqm:Q", title="sqm"),
                                   alt.Tooltip("storey_mid:Q", title="Storey (mid of range)")]),
        alt.Chart(est_pt).mark_point(size=160, shape="diamond", filled=True, stroke="white", strokeWidth=2,
                                     opacity=1).encode(
            x, y, colour, tooltip=[alt.Tooltip("resale_price:Q", format="$,.0f", title="Estimate")]),
    ).properties(height=300).configure_axis(gridColor="#ececec", domainColor="#d0d0d0", tickColor="#d0d0d0")
    st.altair_chart(chart, width="stretch")

    with st.expander(f"Past {flat_type.lower()} sales in this block ({len(same_type)})"):
        st.dataframe(
            same_type.sort_values("month", ascending=False)
            [["month", "storey_mid", "floor_area_sqm", "flat_model", "resale_price"]]
            .rename(columns={"month": "Month", "storey_mid": "Storey (mid)", "floor_area_sqm": "sqm",
                             "flat_model": "Model", "resale_price": "Price"}),
            hide_index=True, width="stretch",
            column_config={"Month": st.column_config.DateColumn(format="MMM YYYY"),
                           "Price": st.column_config.NumberColumn(format="$%d")})

# ---------------------------------------------------------------- schools
st.divider()
st.subheader("Primary schools with distance priority")
near = schools_near(block["lat"], block["lon"], schools)
near["band"] = near["distance_m"].map(lambda d: "Within 1 km" if d <= 1000 else "1–2 km")
s1, s2 = st.columns([3, 2], gap="large")
with s1:
    n1, npop = int((near["distance_m"] <= 1000).sum()), int(((near["distance_m"] <= 1000) & near["popular"]).sum())
    st.markdown(f"**{n1}** school{'s' if n1 != 1 else ''} within 1 km "
                f"({npop} heavily oversubscribed in 2021) and **{len(near) - n1}** more within 2 km.")
    st.dataframe(
        near.assign(popular=near["popular"].map({True: "Yes", False: ""}))
        [["school", "band", "distance_m", "ratio", "popular"]]
        .rename(columns={"school": "School", "band": "Priority band", "distance_m": "Distance (m)",
                         "ratio": "Applicants per place, 2021", "popular": "Top quarter by demand"}),
        hide_index=True, width="stretch",
        column_config={"Distance (m)": st.column_config.NumberColumn(format="%d"),
                       "Applicants per place, 2021": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Distances are straight-line from the block to the school's map point. MOE measures from the "
               "school boundary, so check borderline cases with the official OneMap SchoolQuery tool. "
               "Schools that are never the nearest school to any HDB block are missing from this list.")
with s2:
    flat_layer = pd.DataFrame({"lat": [block["lat"]], "lon": [block["lon"]], "name": [label]})
    rings = pd.DataFrame({"lat": [block["lat"]] * 2, "lon": [block["lon"]] * 2, "radius": [1000, 2000]})
    near["colour"] = near["popular"].map({True: [244, 114, 48], False: [37, 125, 224]})
    near["name"] = near["school"] + " · " + near["distance_m"].round().astype(int).astype(str) + " m"
    st.pydeck_chart(pdk.Deck(
        map_style="light",
        initial_view_state=pdk.ViewState(latitude=block["lat"], longitude=block["lon"], zoom=12.6),
        tooltip={"text": "{name}"},
        layers=[
            pdk.Layer("ScatterplotLayer", rings, get_position="[lon, lat]", get_radius="radius", stroked=True,
                      filled=False, get_line_color=[102, 102, 102], line_width_min_pixels=1),
            pdk.Layer("ScatterplotLayer", near, get_position="[lon, lat]", get_radius=70, radius_min_pixels=5,
                      get_fill_color="colour", get_line_color=[255, 255, 255], stroked=True,
                      line_width_min_pixels=2, pickable=True),
            pdk.Layer("ScatterplotLayer", flat_layer, get_position="[lon, lat]", get_radius=90,
                      radius_min_pixels=7, get_fill_color=[25, 25, 25], get_line_color=[255, 255, 255],
                      stroked=True, line_width_min_pixels=2, pickable=True),
        ]), height=380)
    st.caption("Black: the flat. Orange: top quarter of schools by 2021 demand. Blue: other schools. "
               "Rings: 1 km and 2 km.")

# ---------------------------------------------------------------- evidence
st.divider()
e1, e2 = st.columns(2, gap="large")
if "school_premium" in reports:
    b = next(r for r in reports["school_premium"]["boundary"] if "300" in r["spec"])
    with e1:
        st.subheader("Does school priority cost extra?")
        st.markdown(
            f"Not measurably, in this data. Comparing {b['n']:,} sales just inside and just outside the 1 km "
            f"line of the same popular school, flats inside sold for **{b['premium_pct']:+.1f}%** "
            f"(95% interval {b['ci_low_pct']:+.1f}% to {b['ci_high_pct']:+.1f}%). "
            "So the estimate above is not marked up for school access, and a flat inside the line is "
            "not obviously worse value than one outside it. See the README for method and caveats.")
if "metrics" in reports:
    m = reports["metrics"]["out_of_time"]
    with e2:
        st.subheader("How accurate is the estimate?")
        st.markdown(
            f"Tested on sales in the six months after each of four training cut-offs "
            f"({m['valuer']['n']:,} sales): typical error **{m['valuer']['median_ape']:.1%}**, "
            f"{m['valuer']['within_10pct']:.0%} of estimates within 10% of the sale price. "
            f"Pricing by the town median per sqm instead gives a typical error of "
            f"{m['baseline']['median_ape']:.1%}. The model cannot see renovation, view or facing.")
