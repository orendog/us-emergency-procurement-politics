"""Pull harmonized 15-year (FY2012-FY2026) contract panels from USAspending bulk download API.

Uses default PrimeAwardSummaries columns (no custom columns list, avoiding server-side column-name SQL errors).
Two bulk CSV downloads (cached; reruns skip existing files):
1. fy12_21_def.zip: All FY2012-FY2021 new contracts ($250k-$25M) with any of the 48 disaster/emergency/wildfire/COVID DEF codes (N~20,723).
2. fy12_26_fema_usfs.zip: All FY2012-FY2026 new contracts ($250k-$25M) awarded by FEMA or Forest Service (N~25,129),
   providing a regime-break-free 15-year disaster/wildfire agency panel with national_interest_action_code.

Usage: python scripts/04_pull_fy2012_fy2026_panels.py
"""
import json, time, zipfile
from pathlib import Path
from urllib.parse import urljoin
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parents[1] / "data" / "usaspending"
OUT.mkdir(parents=True, exist_ok=True)
API = "https://api.usaspending.gov"

DEF_CODES = [
    c["code"] for c in json.load(open(ROOT / "data/input/def_codes.json"))["codes"]
    if c["code"] not in {"9", "Q", "QQQ", "1"}
]

BASE = {
    "award_type_codes": ["A", "B", "C", "D"],
    "award_amounts": [{"lower_bound": 250000, "upper_bound": 25000000}],
}

JOBS_SPEC = {
    "fy12_21_def": {
        **BASE,
        "time_period": [{"start_date": "2011-10-01", "end_date": "2021-09-30", "date_type": "new_awards_only"}],
        "def_codes": DEF_CODES,
    },
    "fy12_26_fema_usfs": {
        **BASE,
        "time_period": [{"start_date": "2011-10-01", "end_date": "2026-09-30", "date_type": "new_awards_only"}],
        "agencies": [
            {"type": "awarding", "tier": "subtier", "name": "Federal Emergency Management Agency"},
            {"type": "awarding", "tier": "subtier", "name": "Forest Service"},
        ],
    },
}

def req(method, url, **kw):
    for attempt in range(5):
        try:
            r = requests.request(method, url, timeout=180, **kw)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(3 * (attempt + 1))
                continue
            if not r.ok:
                raise RuntimeError(f"{r.status_code}: {r.text[:600]}")
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))

def main():
    active = {}
    for name, filt in JOBS_SPEC.items():
        zpath = OUT / f"{name}.zip"
        if zpath.exists() and zpath.stat().st_size > 10000:
            print(name, "already cached:", zpath.stat().st_size, flush=True)
            continue
        meta = OUT / f"{name}_job.json"
        if meta.exists():
            job = json.loads(meta.read_text())
        else:
            body = {"filters": filt, "spending_level": ["awards"], "file_format": "csv", "limit": 500000}
            job = req("POST", API + "/api/v2/download/search/", json=body).json()
            meta.write_text(json.dumps(job, indent=2))
        active[name] = job
        print(name, "requested:", job.get("file_name"), flush=True)

    deadline = time.time() + 1800
    while active and time.time() < deadline:
        for name, job in list(active.items()):
            st = req("GET", API + "/api/v2/download/status/", params={"file_name": job["file_name"]}).json()
            print(name, st.get("status"), st.get("total_rows"), flush=True)
            if st.get("status") == "failed":
                raise RuntimeError(f"{name} failed: {st.get('message')}")
            if st.get("status") == "finished":
                url = urljoin(API, st.get("file_url") or job["file_url"])
                content = req("GET", url).content
                tmp = OUT / f"{name}.zip.part"
                tmp.write_bytes(content)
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
