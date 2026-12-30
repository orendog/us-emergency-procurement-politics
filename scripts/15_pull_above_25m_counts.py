#!/usr/bin/env python3
"""Download the same award universes as the master panel WITHOUT the $25 million upper bound,
so the count and dollar share of awards above $25 million can be reported.

Universes (same filters as the master panel build, award_amounts lower bound $250,000, no upper bound):
  1. above_fema_usfs: FEMA + Forest Service awarding subtiers, FY2012-FY2026 new awards.
  2. above_def_fy12_21: DEF-coded awards FY2012-FY2021.
  3. above_def_fy22_26: DEF-coded awards FY2022-FY2026.
"""
import json, time, zipfile
from pathlib import Path
from urllib.parse import urljoin
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parents[1] / "data" / "usaspending_above25m"
OUT.mkdir(parents=True, exist_ok=True)
API = "https://api.usaspending.gov"

DEF_CODES = [
    c["code"] for c in json.load(open(ROOT / "data/input/def_codes.json"))["codes"]
    if c["code"] not in {"9", "Q", "QQQ", "1"}
]
BASE = {"award_type_codes": ["A", "B", "C", "D"], "award_amounts": [{"lower_bound": 250000}]}
JOBS = {
    "above_fema_usfs": {**BASE,
        "time_period": [{"start_date": "2011-10-01", "end_date": "2026-09-30", "date_type": "new_awards_only"}],
        "agencies": [
            {"type": "awarding", "tier": "subtier", "name": "Federal Emergency Management Agency"},
            {"type": "awarding", "tier": "subtier", "name": "Forest Service"}]},
    "above_def_fy12_21": {**BASE,
        "time_period": [{"start_date": "2011-10-01", "end_date": "2021-09-30", "date_type": "new_awards_only"}],
        "def_codes": DEF_CODES},
    "above_def_fy22_26": {**BASE,
        "time_period": [{"start_date": "2021-10-01", "end_date": "2026-09-30", "date_type": "new_awards_only"}],
        "def_codes": DEF_CODES},
}

def req(method, url, **kw):
    for attempt in range(5):
        try:
            r = requests.request(method, url, timeout=180, **kw)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(3 * (attempt + 1)); continue
            if not r.ok:
                raise RuntimeError(f"{r.status_code}: {r.text[:600]}")
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))

def main():
    active = {}
    for name, filt in JOBS.items():
        zpath = OUT / f"{name}.zip"
        if zpath.exists() and zpath.stat().st_size > 10000:
            print(name, "cached", flush=True); continue
        body = {"filters": filt, "spending_level": ["awards"], "file_format": "csv", "limit": 500000}
        job = req("POST", API + "/api/v2/download/search/", json=body).json()
        (OUT / f"{name}_job.json").write_text(json.dumps(job, indent=2))
        active[name] = job
        print(name, "requested", job.get("file_name"), flush=True)
    deadline = time.time() + 2400
    while active and time.time() < deadline:
        for name, job in list(active.items()):
            st = req("GET", API + "/api/v2/download/status/", params={"file_name": job["file_name"]}).json()
            print(name, st.get("status"), st.get("total_rows"), flush=True)
            if st.get("status") == "failed":
                raise RuntimeError(f"{name} failed: {st.get('message')}")
            if st.get("status") == "finished":
                url = urljoin(API, st.get("file_url") or job["file_url"])
                tmp = OUT / f"{name}.zip.part"
                tmp.write_bytes(req("GET", url).content)
                with zipfile.ZipFile(tmp) as z:
                    print(name, "zip contents:", z.namelist(), flush=True)
                tmp.replace(OUT / f"{name}.zip")
                del active[name]
        if active:
            time.sleep(8)
    if active:
        raise TimeoutError(f"Still running: {list(active)}")

if __name__ == "__main__":
    main()
