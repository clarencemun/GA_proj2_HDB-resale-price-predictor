"""Locate blocks that are in the resale register but not in the 2021 extract.

Two open datasets from data.gov.sg are enough, with no geocoding service:

- "HDB Existing Building": an outline for every block, keyed by block number,
  postal code and an internal street code (e.g. NOD05F), but no street name.
- "HDB Property Information": block number and street name as the register
  writes them, plus building attributes, but no location.

The register has no postal codes, so the two are joined through the street
code. A code's street name is learned from blocks whose postal code is already
known. For streets built after 2021, where no block is known, the name is
matched to the unassigned code that has the same set of block numbers.
"""
import pandas as pd

MIN_OVERLAP = 0.9  # share of block numbers that must agree, in both directions


def learn_street_codes(known_blocks: pd.DataFrame, buildings: pd.DataFrame) -> pd.Series:
    """street code -> street name, from blocks matched on postal code and block number."""
    known = known_blocks.dropna(subset=["postal"]).assign(postal=lambda d: d["postal"].astype(str).str.zfill(6))
    m = known.merge(buildings, left_on=["postal", "block"], right_on=["postal_code", "block"])
    names = m.groupby("street_code")["street_name"].agg(lambda s: s.mode().iloc[0])
    if (m.groupby("street_code")["street_name"].nunique() > 1).any():
        raise ValueError("a street code maps to more than one street name")
    return names


def match_new_streets(streets: list[str], street_blocks: pd.Series, code_blocks: pd.Series) -> dict:
    """street name -> street code, by identical block-number sets.

    A match is accepted only if at least MIN_OVERLAP of the street's blocks are
    under the code and at least MIN_OVERLAP of the code's blocks are on the street.
    """
    found = {}
    for street in streets:
        wanted = street_blocks.get(street)
        if not wanted:
            continue
        scored = sorted(((len(wanted & blocks) / len(wanted), len(wanted & blocks) / len(blocks), code)
                         for code, blocks in code_blocks.items()), reverse=True)
        forward, backward, code = scored[0]
        if forward >= MIN_OVERLAP and backward >= MIN_OVERLAP:
            found[street] = code
    if len(set(found.values())) != len(found):
        raise ValueError("two streets matched the same street code")
    return found


def locate(new_blocks: pd.DataFrame, known_blocks: pd.DataFrame, buildings: pd.DataFrame,
           property_info: pd.DataFrame) -> pd.DataFrame:
    """Coordinates and postal code for each of `new_blocks` (block, street_name) that can be placed."""
    code_to_street = learn_street_codes(known_blocks, buildings)
    unassigned = buildings[~buildings["street_code"].isin(code_to_street.index)]
    new_streets = sorted(set(new_blocks["street_name"]) - set(code_to_street.values))
    matched = match_new_streets(new_streets,
                                property_info.groupby("street_name")["block"].agg(set),
                                unassigned.groupby("street_code")["block"].agg(set))
    names = pd.concat([code_to_street, pd.Series({code: street for street, code in matched.items()}, dtype=object)])
    placed = buildings.assign(street_name=buildings["street_code"].map(names)).dropna(subset=["street_name"])
    placed = placed.drop_duplicates(["block", "street_name"])
    out = new_blocks.merge(placed[["block", "street_name", "lat", "lon", "postal_code"]],
                           on=["block", "street_name"], how="inner")
    return out.rename(columns={"postal_code": "postal"})
