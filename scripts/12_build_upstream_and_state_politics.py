#!/usr/bin/env python3
"""
Build state-level political panel (FY2012-FY2026):
  - Governor party & presidential alignment (from Wikidata 2011-2026 pull, verified 50/50 states)
  - U.S. Senate co-partisanship (0, 1, 2 aligned senators from congress-legislators)
  - State presidential two-party vote share & swing-state indicator (|margin| <= 5 pp, 2008-2024)
Run Upstream Stage regressions (OpenFEMA Major Disaster Declarations & Public Assistance Grants)
at both county-FY (47,475 obs) and state-FY (750 obs) levels with state-clustered SEs, 95% CIs, and 80% MDEs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[1]
EXT = BASE / "data" / "external"
OUT = BASE / "outputs"

STATE_NAME_TO_PO = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO",
    "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ",
    "New Mexico": "NM", "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH",
    "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT",
    "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}
FIPS_TO_PO = {
    "01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","12":"FL","13":"GA",
    "15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD",
    "25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ",
    "35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC",
    "46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY",
}

def pres_party_for_fy(fy):
    if 2012 <= fy <= 2016: return "D"
    if 2017 <= fy <= 2020: return "R"
    if 2021 <= fy <= 2024: return "D"
    return "R"

def norm_party(p):
    if not p: return None
    s = str(p).lower()
    if "democrat" in s: return "D"
    if "republican" in s: return "R"
    if "independent" in s or "nonpartisan" in s: return "I"
    return None

def build_governors():
    raw = json.load(open(EXT / "us_governors_wikidata_2011_2026.json"))
    recs = []
    for r in raw:
        po = STATE_NAME_TO_PO.get(r.get("state"))
        if not po: continue
        st = pd.to_datetime(r.get("start"), errors="coerce")
        en = pd.to_datetime(r.get("end"), errors="coerce") if r.get("end") else pd.Timestamp("2027-12-31")
        pt = norm_party(r.get("party"))
        if pd.isna(st): continue
        recs.append({"state": po, "gov": r.get("gov"), "party": pt, "start": st, "end": en})
    gdf = pd.DataFrame(recs)
    rows = []
    missing = []
    for po in sorted(STATE_NAME_TO_PO.values()):
        sub = gdf[gdf["state"] == po]
        for fy in range(2012, 2027):
            ref = pd.Timestamp(f"{fy}-04-01")
            hit = sub[(sub["start"] <= ref) & (sub["end"] >= ref)]
            if len(hit) == 0:
                earlier = sub[sub["start"] <= ref].sort_values("start", ascending=False)
                hit = earlier.head(1)
            if len(hit) == 0:
                missing.append((po, fy))
                rows.append({"state": po, "fy": fy, "gov_party": None, "gov_name": None})
            else:
                hit = hit.sort_values("start", ascending=False)
                gname = str(hit.iloc[0]["gov"])
                pt = hit.iloc[0]["party"]
                if po == "WV" and "Justice" in gname:
                    pt = "D" if fy == 2017 else "R"
                elif po == "RI" and "Chafee" in gname:
                    pt = "I" if fy <= 2013 else "D"
                elif po == "AK" and "Walker" in gname:
                    pt = "I"
                else:
                    pts = [x for x in hit["party"].tolist() if x in ("D", "R", "I")]
                    pt = pts[0] if pts else None
                rows.append({"state": po, "fy": fy, "gov_party": pt, "gov_name": gname})
    return pd.DataFrame(rows), missing

def build_senate():
    legs = json.load(open(EXT / "legislators-historical.json")) + json.load(open(EXT / "legislators-current.json"))
    terms = []
    for leg in legs:
        for t in leg.get("terms", []):
            if t.get("type") != "sen": continue
            st = pd.to_datetime(t.get("start"), errors="coerce")
            en = pd.to_datetime(t.get("end"), errors="coerce")
            if pd.isna(st) or pd.isna(en) or en < pd.Timestamp("2011-10-01"): continue
            pt = norm_party(t.get("party"))
            last = leg.get("name", {}).get("last", "")
            if pt == "I" and last in ("Sanders", "King", "Sinema", "Manchin"):
                pt = "D"
            terms.append({"state": t.get("state"), "party": pt, "start": st, "end": en})
    sdf = pd.DataFrame(terms)
    rows = []
    for po in sorted(STATE_NAME_TO_PO.values()):
        sub = sdf[sdf["state"] == po]
        for fy in range(2012, 2027):
            ref = pd.Timestamp(f"{fy}-04-01")
            hit = sub[(sub["start"] <= ref) & (sub["end"] >= ref)]
            pp = pres_party_for_fy(fy)
            n_al = int((hit["party"] == pp).sum())
            rows.append({
                "state": po, "fy": fy,
                "sen_aligned_cnt": min(n_al, 2),
                "sen_aligned_share": min(n_al, 2) / 2.0,
                "sen_n_found": len(hit),
            })
    return pd.DataFrame(rows)

def build_pres_swing():
    el = pd.read_parquet(EXT / "us_county_results_long.parquet")
    pr = el[(el["office"] == "president") & (el["year"].isin([2008, 2012, 2016, 2020, 2024])) & (el["party_group"].isin(["DEM", "REP"]))].copy()
    agg = pr.groupby(["state_po", "year", "party_group"])["votes"].sum().unstack(fill_value=0).reset_index()
    agg["tot"] = agg["DEM"] + agg["REP"]
    agg["dem_share"] = agg["DEM"] / agg["tot"]
    agg["abs_margin"] = (agg["dem_share"] - 0.5).abs() * 2.0
    agg["is_swing_5pp"] = (agg["abs_margin"] <= 0.05).astype(int)
    agg["is_swing_10pp"] = (agg["abs_margin"] <= 0.10).astype(int)
    lookup = agg.set_index(["state_po", "year"]).to_dict("index")
    rows = []
    for po in sorted(STATE_NAME_TO_PO.values()):
        for fy in range(2012, 2027):
            ey = 2008 if fy == 2012 else (2012 if fy <= 2016 else (2016 if fy <= 2020 else (2020 if fy <= 2024 else 2024)))
            rec = lookup.get((po, ey), {})
            pp = pres_party_for_fy(fy)
            dem_sh = rec.get("dem_share", np.nan)
            pres_vote = dem_sh if pp == "D" else (1.0 - dem_sh) if pd.notna(dem_sh) else np.nan
            rows.append({
                "state": po, "fy": fy, "pres_elec_year": ey,
                "pres_party_fy": pp,
                "pres_state_vote_share": pres_vote,
                "pres_state_abs_margin": rec.get("abs_margin", np.nan),
                "is_swing_state_5pp": rec.get("is_swing_5pp", 0),
                "is_swing_state_10pp": rec.get("is_swing_10pp", 0),
                "pres_won_state": int(pres_vote > 0.5) if pd.notna(pres_vote) else 0,
            })
    return pd.DataFrame(rows)

def fe_ols_cluster(df, y_col, x_cols, entity_col, time_col, cluster_col):
    sub = df[list(dict.fromkeys([y_col, entity_col, time_col, cluster_col] + x_cols))].dropna().copy()
    cols = [y_col] + x_cols
    M = sub[cols].to_numpy(dtype=float)
    ent = sub[entity_col].astype("category").cat.codes.to_numpy()
    tim = sub[time_col].astype("category").cat.codes.to_numpy()
    n_e, n_t = ent.max() + 1, tim.max() + 1
    for _ in range(30):
        for j in range(M.shape[1]):
            sums = np.bincount(ent, weights=M[:, j], minlength=n_e)
            cnts = np.bincount(ent, minlength=n_e)
            M[:, j] -= (sums / np.maximum(cnts, 1))[ent]
            sums_t = np.bincount(tim, weights=M[:, j], minlength=n_t)
            cnts_t = np.bincount(tim, minlength=n_t)
            M[:, j] -= (sums_t / np.maximum(cnts_t, 1))[tim]
    y = M[:, 0]
    X = M[:, 1:]
    mod = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()})
    res = {"n_obs": int(len(y)), "n_clusters": int(sub[cluster_col].nunique()), "y_mean": round(float(sub[y_col].mean()), 4), "coefs": {}}
    for i, c in enumerate(x_cols):
        b = float(mod.params[i])
        se = float(mod.bse[i])
        p = float(mod.pvalues[i])
        res["coefs"][c] = {
            "b": round(b, 4), "se": round(se, 4), "p": round(p, 4),
            "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
            "mde80": round(2.8 * se, 4),
        }
    return res

def main():
    gov, missing_gov = build_governors()
    sen = build_senate()
    sw = build_pres_swing()
    sp = gov.merge(sen, on=["state", "fy"]).merge(sw, on=["state", "fy"])
    sp["gov_pres_aligned"] = np.where(
        sp["gov_party"].isin(["D", "R"]),
        (sp["gov_party"] == sp["pres_party_fy"]).astype(float),
        0.0,
    )
    sp.to_parquet(OUT / "state_politics_fy2012_fy2026.parquet", index=False)

    aw = pd.read_parquet(OUT / "master_awards_fy2012_fy2026_v2.parquet")
    v_all = aw["pop_state"].notna() & aw["rcpt_state"].notna()
    v_50 = aw["pop_cd_clean"].notna() & aw["rcp_cd_clean"].notna()
    v_fema = v_all & (aw["in_fema_usfs_15yr"] == 1)
    v_core = v_all & (aw["in_core_15yr_no_covid"] == 1)
    print(f"State politics rows: {len(sp)}, missing gov: {len(missing_gov)}, gov_party null: {sp['gov_party'].isna().sum()}")
    print(f"Cross-state leakage: all_valid={float((aw.loc[v_all,'pop_state']!=aw.loc[v_all,'rcpt_state']).mean())*100:.2f}%, 50state_cd={float((aw.loc[v_50,'pop_state']!=aw.loc[v_50,'rcpt_state']).mean())*100:.2f}%, fema_usfs={float((aw.loc[v_fema,'pop_state']!=aw.loc[v_fema,'rcpt_state']).mean())*100:.2f}%, core_no_covid={float((aw.loc[v_core,'pop_state']!=aw.loc[v_core,'rcpt_state']).mean())*100:.2f}%")

    fema = pd.read_parquet(OUT / "fema_county_fy_2012_2026.parquet").copy()
    fema["state"] = fema["cfips"].str[:2].map(FIPS_TO_PO)
    fema = fema[fema["state"].notna()].merge(sp, on=["state", "fy"], how="left")
    fema["any_dr"] = fema["any_dr"].astype(float)
    fema["log_pa"] = np.log1p(fema["pa_fed_obligated"].clip(lower=0))

    sf = fema.groupby(["state", "fy"]).agg(
        dr_counties=("any_dr", "sum"),
        any_state_dr=("any_dr", "max"),
        pa_total=("pa_fed_obligated", "sum"),
        gov_pres_aligned=("gov_pres_aligned", "first"),
        sen_aligned_share=("sen_aligned_share", "first"),
        is_swing_state_5pp=("is_swing_state_5pp", "first"),
        pres_won_state=("pres_won_state", "first"),
    ).reset_index()
    sf["log_pa_state"] = np.log1p(sf["pa_total"].clip(lower=0))
    sf["log_dr_counties"] = np.log1p(sf["dr_counties"])

    dec = pd.read_csv(EXT / "DisasterDeclarationsSummaries.csv", dtype=str)
    dec["dt"] = pd.to_datetime(dec["declarationDate"].str[:10], errors="coerce")
    dec["fy"] = np.where(dec["dt"].dt.month >= 10, dec["dt"].dt.year + 1, dec["dt"].dt.year)
    dr_st = dec[(dec["declarationType"] == "DR") & (dec["fy"].between(2012, 2026))].groupby(["state", "fy"])["disasterNumber"].nunique().reset_index(name="n_dr_disasters")
    sf = sf.merge(dr_st, on=["state", "fy"], how="left")
    sf["n_dr_disasters"] = sf["n_dr_disasters"].fillna(0.0)

    x_up = ["gov_pres_aligned", "sen_aligned_share", "is_swing_state_5pp", "pres_won_state"]
    results = {
        "county_fy_any_dr": fe_ols_cluster(fema, "any_dr", x_up, "cfips", "fy", "state"),
        "county_fy_log_pa": fe_ols_cluster(fema, "log_pa", x_up, "cfips", "fy", "state"),
        "state_fy_n_dr_disasters": fe_ols_cluster(sf, "n_dr_disasters", x_up, "state", "fy", "state"),
        "state_fy_log_pa": fe_ols_cluster(sf, "log_pa_state", x_up, "state", "fy", "state"),
        "state_fy_log_dr_counties": fe_ols_cluster(sf, "log_dr_counties", x_up, "state", "fy", "state"),
        "summary_stats": {
            "county_fy_n": int(len(fema)),
            "county_fy_dr_rate": round(float(fema["any_dr"].mean()), 4),
            "state_fy_n": int(len(sf)),
            "state_fy_mean_dr_disasters": round(float(sf["n_dr_disasters"].mean()), 3),
            "state_fy_total_pa_B": round(float(sf["pa_total"].sum() / 1e9), 2),
        },
    }
    with open(OUT / "12_upstream_fema_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
