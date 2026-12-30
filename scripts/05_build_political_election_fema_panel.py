"""Build all external political, committee, election, FEMA disaster, and county-adjacency tables
for this study (FY2012-FY2026, 112th-119th Congresses).

Outputs in ../outputs/:
  - house_members_112_119.parquet (term-level + district-congress summary with committees & elections)
  - fema_county_fy_2012_2026.parquet (county x FY disaster declarations, PA obligations, IA amounts)
  - county_adjacency_pairs.parquet (adjacent 50-state county pairs for Design D)
  - 05_external_panel_summary.json (audit counts)

Usage: python scripts/05_build_political_election_fema_panel.py
"""
import json, re
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
EXT = HERE / "data" / "external"
REF = HERE / "data" / "reference"
OUT = HERE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

STATES50 = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())
AT_LARGE_ALWAYS = {"AK", "DE", "ND", "SD", "VT", "WY"}
FIPS_TO_ST = {"01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY"}
ST_TO_FIPS = {v: k for k, v in FIPS_TO_ST.items()}

HOUSE_MAJ = {112: "R", 113: "R", 114: "R", 115: "R", 116: "D", 117: "D", 118: "R", 119: "R"}
PRES_BY_CONG = {112: "D", 113: "D", 114: "D", 115: "R", 116: "R", 117: "D", 118: "D", 119: "R"}

COMMITTEE_FILES = {
    112: "committee-membership-112th-snapshot-2012-11.yaml",
    113: "committee-membership-113th-snapshot-2014-03.yaml",
    114: "committee-membership-114th-snapshot-2016-05.yaml",
    115: "committee-membership-115th-snapshot-2018-05.yaml",
    116: "committee-membership-116th-snapshot-2020-05.yaml",
    117: "committee-membership-117th-snapshot-2022-05.yaml",
    118: "committee-membership-118th-snapshot-2024-05.yaml",
    119: "committee-membership-119th-snapshot-2026-04.yaml",
}
TARGET_COMMS = ["HSAP", "HSHM", "HSPW", "HSAS", "HSSM"]

def norm_cd(state, dist, congress):
    if pd.isna(state) or state not in STATES50:
        return None
    if state in AT_LARGE_ALWAYS or (state == "MT" and congress <= 117):
        return f"{state}-00"
    try:
        d = int(str(dist).strip())
    except Exception:
        return None
    if d == 0:
        return f"{state}-00"
    if d >= 98:
        return None
    return f"{state}-{d:02d}"

def parse_committee_yaml(path):
    """Parse unitedstates committee-membership YAML without pyyaml dependency."""
    out = {}
    cur = None
    cur_item = None
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        m = re.match(r"^([A-Za-z0-9]+):\s*$", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, [])
            cur_item = None
            continue
        if cur is None:
            continue
        if line.startswith("- "):
            cur_item = {}
            out[cur].append(cur_item)
            rest = line[2:].strip()
            if ":" in rest:
                k, _, v = rest.partition(":")
                cur_item[k.strip()] = v.strip().strip("'\"")
        elif cur_item is not None and ":" in line and line.startswith("  "):
            k, _, v = line.strip().partition(":")
            cur_item[k.strip()] = v.strip().strip("'\"")
    return out

def build_legislators_and_committees():
    leg = json.load(open(EXT / "legislators-historical.json")) + json.load(open(EXT / "legislators-current.json"))
    # First count cumulative House terms per bioguide
    term_rows = []
    for p in leg:
        bg = p["id"].get("bioguide")
        if not bg:
            continue
        rep_terms = [t for t in p["terms"] if t.get("type") == "rep"]
        for idx, t in enumerate(rep_terms, start=1):
            st = t.get("state")
            if st not in STATES50:
                continue
            start = pd.Timestamp(t["start"])
            end = pd.Timestamp(t["end"])
            # Map term to overlapping congresses 112..119
            for cong in range(112, 120):
                cy = 2011 + (cong - 112) * 2
                cs = pd.Timestamp(f"{cy}-01-03")
                ce = pd.Timestamp(f"{cy+2}-01-03")
                ov_s = max(start, cs)
                ov_e = min(end, ce)
                days = (ov_e - ov_s).days
                if days > 0:
                    party_raw = t.get("party", "")
                    party = "D" if party_raw.startswith("Dem") else ("R" if party_raw.startswith("Rep") else "I")
                    cd = norm_cd(st, t.get("district"), cong)
                    if cd:
                        term_rows.append({
                            "congress": cong, "cd": cd, "state": st, "bioguide": bg,
                            "party": party, "term_start": start, "term_end": end,
                            "days_in_congress": days, "seniority_terms": idx,
                        })
    tdf = pd.DataFrame(term_rows)

    # Parse committees for 112..119
    comm_rows = []
    comm_audit = {}
    for cong, fn in COMMITTEE_FILES.items():
        parsed = parse_committee_yaml(EXT / fn)
        comm_audit[str(cong)] = {}
        for cid in TARGET_COMMS:
            members = parsed.get(cid, [])
            bgs = {m.get("bioguide") for m in members if m.get("bioguide")}
            leaders = {m.get("bioguide") for m in members if m.get("bioguide") and m.get("title") in ("Chair", "Chairman", "Chairwoman", "Ranking Member")}
            comm_audit[str(cong)][cid] = len(bgs)
            for bg in bgs:
                comm_rows.append({"congress": cong, "bioguide": bg, "comm": cid, "is_leader": int(bg in leaders)})
    cdf = pd.DataFrame(comm_rows)
    cpiv = cdf.assign(val=1).pivot_table(index=["congress", "bioguide"], columns="comm", values="val", aggfunc="max", fill_value=0).reset_index()
    clead = cdf.groupby(["congress", "bioguide"])["is_leader"].max().reset_index().rename(columns={"is_leader": "comm_leader"})
    tdf = tdf.merge(cpiv, on=["congress", "bioguide"], how="left").merge(clead, on=["congress", "bioguide"], how="left")
    for cid in TARGET_COMMS:
        tdf[cid] = tdf[cid].fillna(0).astype(int)
    tdf["comm_leader"] = tdf["comm_leader"].fillna(0).astype(int)
    tdf["any_key_comm"] = ((tdf["HSAP"] + tdf["HSHM"] + tdf["HSPW"] + tdf["HSAS"]) > 0).astype(int)
    tdf["any_key_comm_plus_sm"] = ((tdf["HSAP"] + tdf["HSHM"] + tdf["HSPW"] + tdf["HSAS"] + tdf["HSSM"]) > 0).astype(int)

    # Pick primary member per (congress, cd) by longest days_in_congress (for district-Congress panel)
    primary = tdf.sort_values("days_in_congress", ascending=False).drop_duplicates(["congress", "cd"]).copy()
    primary["house_maj_party"] = primary["congress"].map(HOUSE_MAJ)
    primary["pres_party"] = primary["congress"].map(PRES_BY_CONG)
    primary["house_maj_aligned"] = (primary["party"] == primary["house_maj_party"]).astype(int)
    primary["pres_aligned"] = (primary["party"] == primary["pres_party"]).astype(int)

    # Save both exact term-level (for date-exact award joins) and primary district-Congress table
    tdf.to_parquet(OUT / "house_terms_112_119.parquet", index=False)
    return primary, comm_audit

def build_elections():
    e = pd.read_parquet(EXT / "us_county_results_long.parquet")
    h = e[e["office"].str.lower().str.contains("house", na=False) & (e["year"] >= 2010) & (e["year"] <= 2024)].copy()
    if "stage" in h.columns:
        gen = h[h["stage"].str.lower().str.contains("gen", na=False)]
        if len(gen) > 0:
            h = gen
    h["congress"] = 112 + (h["year"] - 2010) // 2
    h["cd"] = [norm_cd(st, dist, c) for st, dist, c in zip(h["state_po"], h["district"], h["congress"])]
    h = h[h["cd"].notna()].copy()
    # Map party_group / party to D / R
    pg = h["party_group"].fillna(h["party"]).astype(str).str.upper()
    h["p2"] = np.where(pg.str.startswith("D"), "D", np.where(pg.str.startswith("R"), "R", "O"))
    agg = h.groupby(["year", "congress", "cd", "p2"])["votes"].sum().unstack(fill_value=0).reset_index()
    for c in ["D", "R", "O"]:
        if c not in agg.columns:
            agg[c] = 0.0
    agg["total_votes"] = agg["D"] + agg["R"] + agg["O"]
    agg["two_party_votes"] = agg["D"] + agg["R"]
    agg["contested_2p"] = ((agg["D"] > 0) & (agg["R"] > 0)).astype(int)
    agg["dem_share_2p"] = np.where(agg["two_party_votes"] > 0, agg["D"] / agg["two_party_votes"], np.nan)
    agg["dem_margin"] = agg["dem_share_2p"] - 0.50
    agg["abs_margin"] = agg["dem_margin"].abs()
    agg["winner_2p"] = np.where(agg["dem_margin"] > 0, "D", np.where(agg["dem_margin"] < 0, "R", None))
    agg["pres_party"] = agg["congress"].map(PRES_BY_CONG)
    agg["house_maj_party"] = agg["congress"].map(HOUSE_MAJ)
    agg["pres_margin"] = np.where(agg["pres_party"] == "D", agg["dem_margin"], -agg["dem_margin"])
    agg["maj_margin"] = np.where(agg["house_maj_party"] == "D", agg["dem_margin"], -agg["dem_margin"])
    return agg

def build_fema():
    con = duckdb.connect()
    # 1. Declarations by county x FY (FY2010-FY2026 so lag1/2yr are complete for FY2012)
    dec = pd.read_csv(EXT / "DisasterDeclarationsSummaries.csv", dtype=str)
    dec["decl_date"] = pd.to_datetime(dec["declarationDate"].str[:10], errors="coerce")
    dec["fy"] = np.where(dec["decl_date"].dt.month >= 10, dec["decl_date"].dt.year + 1, dec["decl_date"].dt.year)
    dec["cfips"] = dec["fipsStateCode"].str.zfill(2) + dec["fipsCountyCode"].str.zfill(3)
    dec = dec[(dec["fy"] >= 2010) & (dec["fy"] <= 2026) & (dec["fipsCountyCode"] != "000") & (dec["state"].isin(STATES50))].copy()

    dec_agg = dec.groupby(["cfips", "fy"]).agg(
        n_dr_decl=("declarationType", lambda s: int((s == "DR").sum())),
        n_em_decl=("declarationType", lambda s: int((s == "EM").sum())),
        n_fm_decl=("declarationType", lambda s: int((s == "FM").sum())),
        n_distinct_disasters=("disasterNumber", "nunique"),
        pa_declared=("paProgramDeclared", lambda s: int((s.str.lower() == "true").any())),
        ia_declared=("iaProgramDeclared", lambda s: int((s.str.lower() == "true").any())),
    ).reset_index()

    # 2. Public Assistance obligations by county x FY (using declarationDate FY)
    pa = con.execute(f"""
        SELECT
            LPAD(CAST(stateNumberCode AS VARCHAR), 2, '0') || LPAD(CAST(countyCode AS VARCHAR), 3, '0') AS cfips,
            CASE WHEN EXTRACT(MONTH FROM TRY_CAST(SUBSTR(CAST(declarationDate AS VARCHAR),1,10) AS DATE)) >= 10
                 THEN EXTRACT(YEAR FROM TRY_CAST(SUBSTR(CAST(declarationDate AS VARCHAR),1,10) AS DATE)) + 1
                 ELSE EXTRACT(YEAR FROM TRY_CAST(SUBSTR(CAST(declarationDate AS VARCHAR),1,10) AS DATE)) END AS fy,
            SUM(COALESCE(TRY_CAST(federalShareObligated AS DOUBLE), 0)) AS pa_fed_obligated,
            SUM(COALESCE(TRY_CAST(projectAmount AS DOUBLE), 0)) AS pa_project_amount,
            COUNT(*) AS pa_projects
        FROM read_csv_auto('{EXT / "PublicAssistanceFundedProjectsDetails.csv"}', sample_size=2000)
        WHERE stateAbbreviation IN ({",".join(f"'{s}'" for s in sorted(STATES50))})
          AND countyCode IS NOT NULL AND CAST(countyCode AS VARCHAR) != '0'
        GROUP BY 1, 2
        HAVING fy BETWEEN 2010 AND 2026
    """).df()

    # Full balanced grid of all 50-state counties x FY2010..2026
    adj = pd.read_csv(EXT / "county_adjacency2024.txt", sep="|", dtype=str)
    all_counties = sorted(set(adj["County GEOID"].dropna()) | set(dec_agg["cfips"]) | set(pa["cfips"]))
    all_counties = [c for c in all_counties if len(c) == 5 and c[:2] in FIPS_TO_ST and FIPS_TO_ST[c[:2]] in STATES50]
    grid = pd.MultiIndex.from_product([all_counties, range(2010, 2027)], names=["cfips", "fy"]).to_frame(index=False)
    fema = grid.merge(dec_agg, on=["cfips", "fy"], how="left").merge(pa, on=["cfips", "fy"], how="left")
    for col in ["n_dr_decl", "n_em_decl", "n_fm_decl", "n_distinct_disasters", "pa_declared", "ia_declared", "pa_projects"]:
        fema[col] = fema[col].fillna(0).astype(int)
    for col in ["pa_fed_obligated", "pa_project_amount"]:
        fema[col] = fema[col].fillna(0.0)
    fema = fema.sort_values(["cfips", "fy"])
    fema["any_dr"] = (fema["n_dr_decl"] > 0).astype(int)
    fema["any_dr_em"] = ((fema["n_dr_decl"] + fema["n_em_decl"]) > 0).astype(int)
    fema["any_dr_lag1"] = fema.groupby("cfips")["any_dr"].shift(1).fillna(0).astype(int)
    fema["any_dr_2yr"] = ((fema["any_dr"] + fema["any_dr_lag1"]) > 0).astype(int)
    fema["pa_fed_2yr"] = fema["pa_fed_obligated"] + fema.groupby("cfips")["pa_fed_obligated"].shift(1).fillna(0.0)
    fema = fema[fema["fy"] >= 2012].copy()
    fema["state"] = fema["cfips"].str[:2].map(FIPS_TO_ST)
    fema.to_parquet(OUT / "fema_county_fy_2012_2026.parquet", index=False)

    # County adjacency undirected pairs (50 states only, no self-pairs)
    adj_clean = adj[["County GEOID", "Neighbor GEOID"]].dropna().copy()
    adj_clean.columns = ["c1", "c2"]
    adj_clean = adj_clean[adj_clean["c1"] != adj_clean["c2"]]
    adj_clean = adj_clean[adj_clean["c1"].str[:2].map(FIPS_TO_ST).isin(STATES50) & adj_clean["c2"].str[:2].map(FIPS_TO_ST).isin(STATES50)]
    adj_clean["ca"] = np.minimum(adj_clean["c1"], adj_clean["c2"])
    adj_clean["cb"] = np.maximum(adj_clean["c1"], adj_clean["c2"])
    pairs = adj_clean[["ca", "cb"]].drop_duplicates().reset_index(drop=True)
    pairs["same_state"] = (pairs["ca"].str[:2] == pairs["cb"].str[:2]).astype(int)
    pairs["pair_id"] = pairs["ca"] + "_" + pairs["cb"]
    pairs.to_parquet(OUT / "county_adjacency_pairs.parquet", index=False)
    return fema, pairs

def main():
    primary, comm_audit = build_legislators_and_committees()
    elec = build_elections()
    # Merge elections onto primary district-congress table
    m = primary.merge(elec.drop(columns=["pres_party", "house_maj_party"]), on=["congress", "cd"], how="left")
    m.to_parquet(OUT / "house_members_112_119.parquet", index=False)

    fema, pairs = build_fema()

    summary = {
        "house_district_congress_rows": int(len(m)),
        "by_congress_seats": {str(k): int(v) for k, v in m.groupby("congress").size().items()},
        "committee_counts_by_congress": comm_audit,
        "election_matched_share": round(float(m["dem_margin"].notna().mean()), 4),
        "election_contested_2p_rows": int(m["contested_2p"].fillna(0).sum()),
        "election_party_matches_seated_share": round(float((m.loc[m["winner_2p"].notna(), "winner_2p"] == m.loc[m["winner_2p"].notna(), "party"]).mean()), 4),
        "close_races_abs_margin_lt_5pct": int((m["abs_margin"] < 0.05).sum()),
        "close_races_abs_margin_lt_10pct": int((m["abs_margin"] < 0.10).sum()),
        "close_races_by_congress_lt_5pct": {str(k): int(v) for k, v in m[m["abs_margin"] < 0.05].groupby("congress").size().items()},
        "fema_county_fy_rows": int(len(fema)),
        "fema_counties": int(fema["cfips"].nunique()),
        "fema_county_fy_with_dr": int(fema["any_dr"].sum()),
        "county_adjacency_pairs_total": int(len(pairs)),
        "county_adjacency_pairs_same_state": int(pairs["same_state"].sum()),
    }
    (OUT / "05_external_panel_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
