"""Download the current HDB resale register from data.gov.sg.

    python -m hdb_resale.fetch

Writes data/raw/datagov_resale_2017_onwards.csv.gz. The dataset ("Resale flat
prices based on registration date from Jan-2017 onwards") is updated by HDB
through the month, so the latest month is usually incomplete.
"""
import gzip
import json
import time
import urllib.request

from . import config

DATASET_ID = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
POLL_URL = f"https://api-open.data.gov.sg/v1/public/api/datasets/{DATASET_ID}/poll-download"
EXPECTED_HEADER = ("month,town,flat_type,block,street_name,storey_range,floor_area_sqm,"
                   "flat_model,lease_commence_date,remaining_lease,resale_price")


def _get(url: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "hdb-resale-fetch"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_url(attempts: int = 10) -> str:
    """The API prepares the file on request; poll until the link is ready."""
    for _ in range(attempts):
        data = json.loads(_get(POLL_URL))["data"]
        if data.get("status") == "DOWNLOAD_SUCCESS":
            return data["url"]
        time.sleep(3)
    raise RuntimeError("data.gov.sg did not produce a download link")


def main():
    body = _get(download_url(), timeout=600)
    header = body.split(b"\n", 1)[0].decode().strip()
    if header != EXPECTED_HEADER:
        raise ValueError(f"unexpected columns from data.gov.sg: {header}")
    config.RAW.mkdir(parents=True, exist_ok=True)
    with gzip.open(config.DATAGOV_RESALE, "wb") as f:
        f.write(body)
    rows = len(body.splitlines()) - 1
    print(f"wrote {config.DATAGOV_RESALE.relative_to(config.ROOT)}: {rows:,} transactions")


if __name__ == "__main__":
    main()
