"""Geocode unique recipient street addresses in the FY2022-FY2026 award dataset with the free Census batch geocoder.

Purpose: obtain coordinates so recipient districts can be assigned on the congressional map that was actually in
effect on each award date (116th-Congress map for the 117th Congress, 118th map, 119th map), instead of relying on
USAspending's "original"/"current" district fields. Diagnostic only; cached so reruns do not re-request.

Usage: python scripts/02_geocode_recipient_addresses.py
Output: ../data/recipient_geocodes.csv
"""
import io
import time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "data" / "recipient_geocodes.csv"
URL = "https://geocoding.geo.census.gov/geocoder/locations/addressbatch"

def main():
    d = pd.read_parquet(ROOT / "data/input/research_awards_fy2022_fy2026.parquet")
    a = d[["rcpt_addr1", "rcpt_city", "rcpt_state", "rcpt_zip5"]].fillna("").drop_duplicates().reset_index(drop=True)
    a = a[(a.rcpt_addr1 != "") & (a.rcpt_state != "")]
    a["uid"] = range(len(a))
    done = pd.read_csv(OUT, dtype=str) if OUT.exists() else None
    if done is not None:
        print("cache exists:", len(done))
        return
    results = []
    B = 2000
    for i in range(0, len(a), B):
        chunk = a.iloc[i:i + B]
        buf = io.StringIO()
        chunk[["uid", "rcpt_addr1", "rcpt_city", "rcpt_state", "rcpt_zip5"]].to_csv(buf, index=False, header=False)
        for attempt in range(4):
            try:
                r = requests.post(URL, files={"addressFile": ("addr.csv", buf.getvalue())},
                                  data={"benchmark": "Public_AR_Current"}, timeout=600)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print("retry", attempt, e, flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError("geocoder failed")
        res = pd.read_csv(io.StringIO(r.text), header=None, dtype=str,
                          names=["uid", "input", "match", "match_type", "matched_addr", "lonlat", "tigerline", "side"])
        results.append(res)
        print("batch", i, len(res), (res.match == "Match").sum(), flush=True)
    res = pd.concat(results)
    res["uid"] = res.uid.astype(int)
    m = a.merge(res[["uid", "match", "match_type", "matched_addr", "lonlat"]], on="uid", how="left")
    ll = m.lonlat.fillna(",").str.split(",", expand=True)
    m["lon"] = pd.to_numeric(ll[0], errors="coerce")
    m["lat"] = pd.to_numeric(ll[1], errors="coerce")
    m.drop(columns=["lonlat"]).to_csv(OUT, index=False)
    print("saved", len(m), "matched", int((m.match == "Match").sum()))

if __name__ == "__main__":
    main()
