"""Download current HDB open data from data.gov.sg.

    python -m hdb_resale.fetch

Writes three files to data/raw:

- datagov_resale_2017_onwards.csv.gz        the resale register ("Resale flat prices based on
                                            registration date from Jan-2017 onwards"); HDB updates it
                                            through the month, so the latest month is usually incomplete
- datagov_hdb_property_information.csv      block, street and building attributes
- datagov_hdb_building_centroids.csv        block, street code, postal code and the centre of each
                                            block's outline, reduced from the 57 MB "HDB Existing
                                            Building" GeoJSON
"""
import csv
import gzip
import json
import time
import urllib.request

from . import config

RESALE_ID = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
PROPERTY_ID = "d_17f5382f26140b1fdae0ba2ef6239d2f"
BUILDINGS_ID = "d_16b157c52ed637edd6ba1232e026258d"
POLL_URL = "https://api-open.data.gov.sg/v1/public/api/datasets/{}/poll-download"
EXPECTED_HEADER = ("month,town,flat_type,block,street_name,storey_range,floor_area_sqm,"
                   "flat_model,lease_commence_date,remaining_lease,resale_price")


def _get(url: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "hdb-resale-fetch"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_url(dataset_id: str, attempts: int = 10) -> str:
    """The API prepares the file on request; poll until the link is ready."""
    for _ in range(attempts):
        data = json.loads(_get(POLL_URL.format(dataset_id)))["data"]
        # Tables report a status while the file is prepared; stored files return the link at once.
        if data.get("url") and data.get("status", "DOWNLOAD_SUCCESS") == "DOWNLOAD_SUCCESS":
            return data["url"]
        time.sleep(3)
    raise RuntimeError("data.gov.sg did not produce a download link")


def fetch(dataset_id: str) -> bytes:
    return _get(download_url(dataset_id), timeout=900)


def ring_centre(geometry: dict) -> tuple[float, float]:
    """(lat, lon) at the mean of the outer ring's vertices; ample for a single block."""
    ring = geometry["coordinates"][0] if geometry["type"] == "Polygon" else geometry["coordinates"][0][0]
    return (sum(p[1] for p in ring) / len(ring), sum(p[0] for p in ring) / len(ring))


def main():
    config.RAW.mkdir(parents=True, exist_ok=True)

    body = fetch(RESALE_ID)
    header = body.split(b"\n", 1)[0].decode().strip()
    if header != EXPECTED_HEADER:
        raise ValueError(f"unexpected columns from data.gov.sg: {header}")
    with gzip.open(config.DATAGOV_RESALE, "wb") as f:
        f.write(body)
    print(f"{config.DATAGOV_RESALE.name}: {len(body.splitlines()) - 1:,} transactions")

    config.DATAGOV_PROPERTY.write_bytes(fetch(PROPERTY_ID))
    print(f"{config.DATAGOV_PROPERTY.name}: written")

    features = json.loads(fetch(BUILDINGS_ID))["features"]
    with open(config.DATAGOV_BUILDINGS, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["block", "street_code", "postal_code", "lat", "lon"])
        for feature in features:
            p = feature["properties"]
            lat, lon = ring_centre(feature["geometry"])
            out.writerow([p["BLK_NO"], p["ST_COD"], p["POSTAL_COD"], f"{lat:.7f}", f"{lon:.7f}"])
    print(f"{config.DATAGOV_BUILDINGS.name}: {len(features):,} blocks")


if __name__ == "__main__":
    main()
