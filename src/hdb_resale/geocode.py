"""Find coordinates for blocks that are in the resale register but not in the 2021 extract.

    python -m hdb_resale.geocode

Uses the OneMap search API, which needs an account token. Set ONEMAP_TOKEN, or
run where a proxy adds the Authorization header. Results are appended to
data/raw/onemap_blocks.csv, so an interrupted run resumes where it stopped and
blocks that could not be found are not asked for again.
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from . import config, ingest

SEARCH_URL = "https://www.onemap.gov.sg/api/common/elastic/search"
PAUSE_S = 0.3  # stay well under OneMap's rate limit

# HDB abbreviates street names; OneMap indexes the full form.
ABBREVIATIONS = {
    "AVE": "AVENUE", "BT": "BUKIT", "CL": "CLOSE", "CRES": "CRESCENT", "CTRL": "CENTRAL",
    "C'WEALTH": "COMMONWEALTH", "DR": "DRIVE", "GDNS": "GARDENS", "HTS": "HEIGHTS", "JLN": "JALAN",
    "KG": "KAMPONG", "LOR": "LORONG", "MKT": "MARKET", "NTH": "NORTH", "PK": "PARK", "PL": "PLACE",
    "RD": "ROAD", "ST": "STREET", "ST.": "SAINT", "STH": "SOUTH", "TER": "TERRACE", "TG": "TANJONG",
    "UPP": "UPPER",
}


def expand_street(street: str) -> str:
    """"BT BATOK ST 25" -> "BUKIT BATOK STREET 25". A leading ST. is Saint, not Street."""
    words = street.split()
    return " ".join(ABBREVIATIONS.get(w, w) for w in words)


def pick(results: list[dict], block: str) -> dict | None:
    """The first result whose block number is the one asked for."""
    for r in results:
        if str(r.get("BLK_NO", "")).strip().upper() == block.upper():
            return r
    return None


def search(query: str) -> list[dict]:
    url = SEARCH_URL + "?" + urllib.parse.urlencode(
        {"searchVal": query, "returnGeom": "Y", "getAddrDetails": "Y", "pageNum": 1})
    headers = {"User-Agent": "hdb-resale-geocode"}
    if os.environ.get("ONEMAP_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["ONEMAP_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
        return json.loads(response.read()).get("results", [])


def locate(block: str, street: str) -> dict | None:
    for name in dict.fromkeys([street, expand_street(street)]):
        hit = pick(search(f"{block} {name}"), block)
        if hit:
            return hit
        time.sleep(PAUSE_S)
    return None


def missing_blocks() -> pd.DataFrame:
    known = pd.MultiIndex.from_frame(ingest.make_blocks(ingest.read_raw())[["block", "street_name"]])
    register = ingest.read_datagov()[["block", "street_name"]].drop_duplicates()
    return register[~pd.MultiIndex.from_frame(register).isin(known)].reset_index(drop=True)


def main():
    todo = missing_blocks()
    done = pd.read_csv(config.ONEMAP_BLOCKS, dtype=str) if config.ONEMAP_BLOCKS.exists() else \
        pd.DataFrame(columns=["block", "street_name", "lat", "lon", "postal"])
    todo = todo[~pd.MultiIndex.from_frame(todo).isin(pd.MultiIndex.from_frame(done[["block", "street_name"]]))]
    print(f"{len(todo)} blocks to look up ({len(done)} already done)")
    rows = done.to_dict("records")
    try:
        for n, (block, street) in enumerate(todo.itertuples(index=False), 1):
            hit = locate(block, street)
            rows.append({"block": block, "street_name": street,
                         "lat": hit["LATITUDE"] if hit else "", "lon": hit["LONGITUDE"] if hit else "",
                         "postal": re.sub(r"\D", "", hit.get("POSTAL", "")) if hit else ""})
            time.sleep(PAUSE_S)
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}")
    except urllib.error.HTTPError as e:
        print(f"stopped: OneMap returned HTTP {e.code}" + (" (token missing, wrong or expired)" if e.code in (401, 403) else ""))
    finally:
        out = pd.DataFrame(rows)
        out.to_csv(config.ONEMAP_BLOCKS, index=False)
        found = (out["lat"].astype(str) != "").sum() if len(out) else 0
        print(f"{config.ONEMAP_BLOCKS.relative_to(config.ROOT)}: {found} located, {len(out) - found} not found")


if __name__ == "__main__":
    main()
