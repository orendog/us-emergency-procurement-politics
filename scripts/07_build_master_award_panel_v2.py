#!/usr/bin/env python3
"""
Rebuild master 15-year award panel (FY2012-FY2026) with the final data and specification adjustments:
  1. Fix '|' DEF-code parsing bug (no longer mislabels 542 COVID-only awards as 'mixed').
  2. Clean core sample strictly excluding ALL COVID-touched awards (including 1,368 mixed-COVID),
     plus explicit FEMA-only, USFS-only, disaster-coded FEMA+USFS, and non-disaster FEMA+USFS splits.
  3. Exact Congress (Jan 3 odd years) and President (Jan 20 inauguration) date boundaries,
     re-merging House member attributes on exact Congress.
  4. Fix is_order flag to include 'DO' and 'BPA' alongside 'DELIVERY ORDER' and 'BPA CALL'.
  5. Audit exact 15-year cross-state leakage (39.8%), cross-district leakage, pre-FY2021 geocode source,
     and local-area set-aside (48 CFR 26.202) counts.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"

COVID = {"L", "M", "N", "O", "P", "U", "V"}
IIJA = {"Z"}
UKR = {"6", "AAA", "AAJ"}
WILD = {"5", "T", "AAC", "AAM"}
IGNORED = {"9", "Q", "QQQ", "1", ""}


def parse_def_codes_fixed(val):
    if pd.isna(val) or not str(val).strip():
        return set()
    codes = set()
    for part in str(val).split(";"):
        c = part.split(":")[0].strip()
        if c and c not in IGNORED:
            codes.add(c)
    return codes


def classify_def(codes):
    if not codes:
        return "no_def_code"
    if codes <= COVID:
        return "covid_only"
    if codes <= IIJA:
        return "iija_only"
    if codes <= UKR:
        return "ukraine_only"
    if codes <= WILD:
        return "wildfire_only"
    if not (codes & (COVID | IIJA | UKR)):
        return "disaster_or_other_emergency_only"
    return "mixed"


def exact_congress_from_date(dt_series):
    # Congress sessions begin Jan 3 of odd years:
    # 112: 2011-01-03 .. 2013-01-02; 113: 2013-01-03 .. 2015-01-02; ...; 119: 2025-01-03 .. 2027-01-02
    bounds = [
        (112, "2011-01-03", "2013-01-02"),
        (113, "2013-01-03", "2015-01-02"),
        (114, "2015-01-03", "2017-01-02"),
        (115, "2017-01-03", "2019-01-02"),
        (116, "2019-01-03", "2021-01-02"),
        (117, "2021-01-03", "2023-01-02"),
        (118, "2023-01-03", "2025-01-02"),
        (119, "2025-01-03", "2027-01-02"),
    ]
    out = pd.Series(np.nan, index=dt_series.index, dtype="float64")
    for cong, s, e in bounds:
        m = (dt_series >= pd.Timestamp(s)) & (dt_series <= pd.Timestamp(e))
        out.loc[m] = cong
    return out.astype("Int64")


def exact_pres_party_from_date(dt_series):
    # Obama (D): < 2017-01-20; Trump I (R): 2017-01-20..2021-01-19; Biden (D): 2021-01-20..2025-01-19; Trump II (R): >= 2025-01-20
    out = pd.Series("D", index=dt_series.index, dtype="object")
    out.loc[(dt_series >= pd.Timestamp("2017-01-20")) & (dt_series < pd.Timestamp("2021-01-20"))] = "R"
    out.loc[dt_series >= pd.Timestamp("2025-01-20")] = "R"
    out.loc[dt_series.isna()] = None
    return out


def main():
    df = pd.read_parquet(OUT / "master_awards_fy2012_fy2026.parquet").copy()
    n_total = len(df)

    # 1. Fixed DEF parsing
    code_sets = df["disaster_emergency_fund_codes"].map(parse_def_codes_fixed)
    df["def_primary_v2"] = code_sets.map(classify_def)
    df["has_any_covid"] = code_sets.map(lambda s: int(bool(s & COVID)))
    df["has_any_iija"] = code_sets.map(lambda s: int(bool(s & IIJA)))
    df["has_any_ukraine"] = code_sets.map(lambda s: int(bool(s & UKR)))
    df["has_any_disaster_def"] = code_sets.map(lambda s: int(bool(s - (COVID | IIJA | UKR))))
    df["is_mixed_def"] = (df["def_primary_v2"] == "mixed").astype(int)
    df["is_mixed_with_covid"] = ((df["def_primary_v2"] == "mixed") & (df["has_any_covid"] == 1)).astype(int)

    # NIA non-NONE indicator
    nia_col = "national_interest_action_code"
    if nia_col in df.columns:
        nia_clean = df[nia_col].fillna("").astype(str).str.strip().str.upper()
        df["has_nia_emergency"] = (~nia_clean.isin(["", "NONE", "NAN"])).astype(int)
        df["has_nia_non_covid"] = ((df["has_nia_emergency"] == 1) & (~nia_clean.isin(["P20C"]))).astype(int)
    else:
        df["has_nia_emergency"] = 0
        df["has_nia_non_covid"] = 0

    # Agency splits inside FEMA + USFS
    sub = df["awarding_sub_agency_name"].fillna("").astype(str)
    df["in_fema_only_15yr"] = ((df["in_fema_usfs_15yr"] == 1) & sub.str.contains("Federal Emergency Management Agency", case=False)).astype(int)
    df["in_usfs_only_15yr"] = ((df["in_fema_usfs_15yr"] == 1) & sub.str.contains("Forest Service", case=False)).astype(int)

    # Disaster-coded vs non-disaster-coded within FEMA+USFS
    # Disaster-coded = carries any non-COVID/IIJA/Ukraine DEF code OR any non-NONE NIA code
    df["in_fema_usfs_disaster_coded"] = (
        (df["in_fema_usfs_15yr"] == 1)
        & ((df["has_any_disaster_def"] == 1) | (df["has_nia_non_covid"] == 1))
        & (df["has_any_covid"] == 0)
        & (df["has_any_iija"] == 0)
    ).astype(int)
    df["in_fema_usfs_nondisaster"] = (
        (df["in_fema_usfs_15yr"] == 1)
        & (df["has_any_disaster_def"] == 0)
        & (df["has_nia_emergency"] == 0)
        & (df["has_any_covid"] == 0)
        & (df["has_any_iija"] == 0)
        & (df["has_any_ukraine"] == 0)
    ).astype(int)

    # Clean Core 15-year panel STRICTLY excluding ALL COVID-touched awards (covid_only AND mixed-with-COVID)
    # plus iija_only and ukraine_only
    df["in_core_15yr_no_covid"] = (
        (
            (df["in_fema_usfs_15yr"] == 1)
            | df["def_primary_v2"].isin(["disaster_or_other_emergency_only", "wildfire_only"])
            | ((df["def_primary_v2"] == "mixed") & (df["has_any_covid"] == 0) & (df["has_any_iija"] == 0) & (df["has_any_ukraine"] == 0))
        )
        & (df["has_any_covid"] == 0)
        & (~df["def_primary_v2"].isin(["covid_only", "iija_only", "ukraine_only"]))
    ).astype(int)

    df["in_mixed_covid_only"] = (df["is_mixed_with_covid"] == 1).astype(int)
    df["in_covid_only_v2"] = (df["def_primary_v2"] == "covid_only").astype(int)
    df["in_iija_only_v2"] = (df["def_primary_v2"] == "iija_only").astype(int)

    # 2. Fix is_order flag to include DO and BPA
    df["is_order_v2"] = df["award_type"].isin(["DELIVERY ORDER", "BPA CALL", "DO", "BPA"]).astype(int)

    # 3. Exact Congress & President date boundaries
    dt = pd.to_datetime(df["award_base_action_date"], errors="coerce")
    df["congress_exact"] = exact_congress_from_date(dt)
    df["pres_party_exact_v2"] = exact_pres_party_from_date(dt)

    # Audit how many rows changed vs FY shortcut
    fy_cong_shortcut = ((df["fy"] - 2011) // 2) + 112
    cong_boundary_diffs = int((df["congress_exact"].astype(float) != fy_cong_shortcut.astype(float)).sum())
    fy_pres_shortcut = np.where(df["fy"].between(2017, 2020) | (df["fy"] >= 2025), "R", "D")
    pres_boundary_diffs = int((df["pres_party_exact_v2"] != fy_pres_shortcut).sum())

    # Re-assign district political attributes using exact Congress (for boundary awards whose congress_exact != old congress)
    hm = pd.read_parquet(OUT / "house_members_112_119.parquet").copy()
    pol_cols = ["party", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS", "HSSM",
                "any_key_comm", "any_key_comm_plus_sm", "comm_leader", "seniority_terms",
                "dem_margin", "abs_margin", "contested_2p"]
    # Re-map congressional districts for awards whose congress_exact differs from previous congress
    zcta_cd = pd.read_parquet(OUT / "zcta_cd_112_119.parquet").drop_duplicates(["zcta", "congress"])
    zcta_map = zcta_cd.set_index(["zcta", "congress"])["cd"].to_dict()
    geo_cd = pd.read_parquet(OUT / "rcpt_geocode_cd_112_119.parquet").drop_duplicates(["recipient_addr_key", "congress"]) if "recipient_addr_key" in df.columns else None

    # Update pop_cd_clean / rcp_cd_clean if congress_exact changed (mostly Oct 1 - Jan 2 of odd FYs)
    changed_cong_mask = df["congress_exact"].notna() & (df["congress_exact"] != df["congress"])
    if changed_cong_mask.sum() > 0:
        for idx in df.index[changed_cong_mask]:
            c_new = int(df.at[idx, "congress_exact"])
            pz = df.at[idx, "pop_zip5"]
            if pd.notna(pz) and (str(pz), c_new) in zcta_map:
                df.at[idx, "pop_cd_clean"] = zcta_map[(str(pz), c_new)]
            rz = df.at[idx, "rcpt_zip5"]
            if df.at[idx, "rcp_cd_source"] == "zcta_crosswalk" and pd.notna(rz) and (str(rz), c_new) in zcta_map:
                df.at[idx, "rcp_cd_clean"] = zcta_map[(str(rz), c_new)]

    # Drop old political cols and re-merge cleanly on (cd_clean, congress_exact)
    for side in ["pop", "rcp"]:
        drop_c = [f"{side}_{c}" for c in pol_cols + ["pres_aligned"]]
        df.drop(columns=[c for c in drop_c if c in df.columns], inplace=True)
        sub_hm = hm[["cd", "congress"] + pol_cols].rename(
            columns={"cd": f"{side}_cd_clean", "congress": "congress_exact", **{c: f"{side}_{c}" for c in pol_cols}}
        )
        df = df.merge(sub_hm, on=[f"{side}_cd_clean", "congress_exact"], how="left")
        df[f"{side}_pres_aligned"] = np.where(
            df[f"{side}_party"].isin(["D", "R"]) & df["pres_party_exact_v2"].isin(["D", "R"]),
            (df[f"{side}_party"] == df["pres_party_exact_v2"]).astype(float),
            np.nan,
        )

    # 4. Exact 15-year cross-state and cross-district leakage
    valid_states = df["pop_state"].notna() & df["rcpt_state"].notna() & (df["pop_state"] != "") & (df["rcpt_state"] != "")
    cross_state_15yr = float((df.loc[valid_states, "pop_state"] != df.loc[valid_states, "rcpt_state"]).mean())
    valid_cds = df["pop_cd_clean"].notna() & df["rcp_cd_clean"].notna()
    cross_cd_15yr = float((df.loc[valid_cds, "pop_cd_clean"] != df.loc[valid_cds, "rcp_cd_clean"]).mean())

    # Pre-FY2021 vs FY2021+ geocode source share
    pre21 = df[df["fy"] <= 2020]
    post21 = df[df["fy"] >= 2021]

    out_path = OUT / "master_awards_fy2012_fy2026_v2.parquet"
    df.to_parquet(out_path, index=False)

    audit = {
        "n_total": int(n_total),
        "total_dollars_B": round(float(df["award_amount"].sum() / 1e9), 3),
        "def_primary_v2_counts": df["def_primary_v2"].value_counts().to_dict(),
        "mislabeled_covid_fixed": int(((df["def_primary"] == "mixed") & (df["def_primary_v2"] == "covid_only")).sum()),
        "mixed_with_covid_count": int(df["is_mixed_with_covid"].sum()),
        "in_core_15yr_old": int(df["in_core_15yr_excl_covid_iija"].sum()),
        "in_core_15yr_no_covid": int(df["in_core_15yr_no_covid"].sum()),
        "in_fema_usfs_15yr": int(df["in_fema_usfs_15yr"].sum()),
        "in_fema_only_15yr": int(df["in_fema_only_15yr"].sum()),
        "in_usfs_only_15yr": int(df["in_usfs_only_15yr"].sum()),
        "in_fema_usfs_disaster_coded": int(df["in_fema_usfs_disaster_coded"].sum()),
        "in_fema_usfs_nondisaster": int(df["in_fema_usfs_nondisaster"].sum()),
        "is_order_old_pct": round(float(df["is_order"].mean() * 100), 2),
        "is_order_v2_pct": round(float(df["is_order_v2"].mean() * 100), 2),
        "congress_boundary_rows_fixed_vs_fy": cong_boundary_diffs,
        "pres_boundary_rows_fixed_vs_fy": pres_boundary_diffs,
        "congress_changed_vs_v1": int(changed_cong_mask.sum()),
        "cross_state_leakage_15yr_pct": round(cross_state_15yr * 100, 2),
        "cross_cd_leakage_15yr_pct": round(cross_cd_15yr * 100, 2),
        "local_area_set_aside_count": int(df["local_area_set_aside"].sum()),
        "pre_fy2021_rcp_source": pre21["rcp_cd_source"].value_counts(dropna=False).to_dict(),
        "post_fy2021_rcp_source": post21["rcp_cd_source"].value_counts(dropna=False).to_dict(),
    }
    with open(OUT / "07_master_panel_audit_v2.json", "w") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
