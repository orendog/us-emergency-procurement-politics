"""Build the harmonized 15-year (FY2012-FY2026, 112th-119th Congresses) master award dataset for this study.

Combines:
  1. data/usaspending/fy12_26_fema_usfs.zip (25,129 FEMA + USFS new contracts, FY2012-FY2026)
  2. data/usaspending/fy12_21_def.zip (20,723 DEF-code new contracts, FY2012-FY2021)
  3. data/input/research_awards_fy2022_fy2026.parquet (15,821 DEF-code new contracts, FY2022-FY2026)

Assigns redistricting-safe districts for 112th-119th Congresses without relying on USAspending's corrupted
"original" recipient district field, merges political/committee/election variables for both PoP and Recipient
districts, and saves ../outputs/master_awards_fy2012_fy2026.parquet + ../outputs/07_master_panel_audit.json.

Usage: python scripts/07_build_master_award_panel.py
"""
import json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "outputs"
USA = HERE / "data" / "usaspending"

STATES50 = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())
AT_LARGE_ALWAYS = {"AK", "DE", "ND", "SD", "VT", "WY"}
FIPS_TO_ST = {"01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY"}
ST_TO_FIPS = {v: k for k, v in FIPS_TO_ST.items()}

COVID = {"L", "M", "N", "O", "P", "U", "V"}
IIJA = {"Z"}
UKRAINE = {"6", "AAA", "AAJ"}
WILDFIRE = {"5", "T", "AAC", "AAM"}

USE_COLS = [
    "contract_award_unique_key", "award_id_piid", "parent_award_id_piid", "parent_award_agency_id",
    "award_type", "total_obligated_amount", "award_base_action_date", "award_base_action_date_fiscal_year",
    "awarding_agency_name", "awarding_sub_agency_name", "funding_agency_name", "funding_sub_agency_name",
    "recipient_uei", "recipient_name", "recipient_parent_uei", "recipient_parent_name",
    "recipient_address_line_1", "recipient_city_name", "recipient_state_code", "recipient_zip_4_code",
    "prime_award_summary_recipient_county_fips_code", "recipient_country_code",
    "prime_award_summary_recipient_cd_original", "prime_award_summary_recipient_cd_current",
    "primary_place_of_performance_country_code", "primary_place_of_performance_state_code",
    "primary_place_of_performance_city_name", "primary_place_of_performance_zip_4",
    "prime_award_summary_place_of_performance_county_fips_code",
    "prime_award_summary_place_of_performance_cd_original", "prime_award_summary_place_of_performance_cd_current",
    "naics_code", "product_or_service_code", "extent_competed_code", "extent_competed",
    "type_of_set_aside_code", "type_of_set_aside", "local_area_set_aside_code",
    "number_of_offers_received", "fair_opportunity_limited_sources_code",
    "national_interest_action_code", "national_interest_action",
    "disaster_emergency_fund_codes",
]

def read_zip_csv(path):
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, dtype=str, usecols=lambda c: c in set(USE_COLS))
    return df

def congress_of_series(dts):
    y = dts.dt.year
    m = dts.dt.month
    day = dts.dt.day
    before_jan3 = (m == 1) & (day < 3)
    # Odd year >= Jan 3 starts a new Congress; even year continues prior odd year; Jan 1-2 of odd year is prior Congress
    start_year = np.where((y % 2 == 1) & (~before_jan3), y, np.where(y % 2 == 0, y - 1, y - 2))
    return 112 + (start_year - 2011) // 2

def parse_def_codes(val):
    if pd.isna(val) or not str(val).strip():
        return set()
    # USAspending CSV formats DEF codes like "V: Non-emergency P.L. 117-2; Z: ..." or "V;Z"
    parts = [p.strip() for p in str(val).replace("|", ";").split(";") if p.strip()]
    codes = set()
    for p in parts:
        c = p.split(":")[0].strip()
        if c and c not in {"9", "Q", "QQQ", "1"}:
            codes.add(c)
    return codes

def classify_def_primary(codes):
    if not codes: return "no_def_code"
    if codes <= COVID: return "covid_only"
    if codes <= IIJA: return "iija_only"
    if codes <= UKRAINE: return "ukraine_only"
    if codes <= WILDFIRE: return "wildfire_only"
    if not (codes & (COVID | IIJA | UKRAINE)): return "disaster_or_other_emergency_only"
    return "mixed"

def norm_zip5(s):
    z = s.fillna("").astype(str).str.replace(r"[^0-9]", "", regex=True).str[:5]
    return np.where(z.str.len() == 5, z, None)

def norm_cfips(s):
    c = s.fillna("").astype(str).str.replace(r"[^0-9]", "", regex=True)
    return np.where(c.str.len() == 5, c, None)

def norm_cd_str(cd, cong):
    if pd.isna(cd) or "-" not in str(cd): return None
    st, _, num = str(cd).strip().partition("-")
    if st not in STATES50: return None
    if st in AT_LARGE_ALWAYS or (st == "MT" and cong <= 117): return f"{st}-00"
    try: d = int(num)
    except: return None
    if d == 0: return f"{st}-00"
    if d >= 98: return None
    return f"{st}-{d:02d}"

def main():
    # 1. Load new pulls
    fema_usfs = read_zip_csv(USA / "fy12_26_fema_usfs.zip")
    fema_usfs["src_fema_usfs"] = 1
    def12_21 = read_zip_csv(USA / "fy12_21_def.zip")
    def12_21["src_def12_21"] = 1

    # 2. Load existing FY22-26 DEF pull (data/input/research_awards_fy2022_fy2026.parquet) and align columns
    r22 = pd.read_parquet(ROOT / "data/input/research_awards_fy2022_fy2026.parquet")
    r22_aligned = pd.DataFrame({
        "contract_award_unique_key": r22["generated_internal_id"],
        "award_id_piid": r22["award_id"],
        "parent_award_id_piid": r22["download_parent_award_id_piid"],
        "parent_award_agency_id": r22["download_parent_award_agency_id"],
        "award_type": r22["award_type"],
        "total_obligated_amount": r22["award_amount"].astype(str),
        "award_base_action_date": r22["download_award_base_action_date"],
        "award_base_action_date_fiscal_year": r22["award_fy"].astype(str),
        "awarding_agency_name": r22["awarding_agency"],
        "awarding_sub_agency_name": r22["awarding_sub_agency"],
        "funding_agency_name": r22["funding_agency"],
        "funding_sub_agency_name": r22["funding_sub_agency"],
        "recipient_uei": r22["recipient_uei"],
        "recipient_name": r22["recipient_name"],
        "recipient_parent_uei": r22["download_recipient_parent_uei"],
        "recipient_parent_name": r22["download_recipient_parent_name"],
        "recipient_address_line_1": r22["rcpt_addr1"],
        "recipient_city_name": r22["rcpt_city"],
        "recipient_state_code": r22["rcpt_state"],
        "recipient_zip_4_code": r22["rcpt_zip5"],
        "prime_award_summary_recipient_county_fips_code": np.where(
            r22["rcpt_state"].isin(ST_TO_FIPS) & r22["rcpt_county_code"].notna(),
            r22["rcpt_state"].map(ST_TO_FIPS) + r22["rcpt_county_code"].fillna("").str.zfill(3), None
        ),
        "recipient_country_code": r22["rcpt_country"],
        "prime_award_summary_recipient_cd_original": r22["download_prime_award_summary_recipient_cd_original"],
        "prime_award_summary_recipient_cd_current": r22["download_prime_award_summary_recipient_cd_current"],
        "primary_place_of_performance_country_code": r22["pop_country"],
        "primary_place_of_performance_state_code": r22["pop_state"],
        "primary_place_of_performance_city_name": r22["pop_city"],
        "primary_place_of_performance_zip_4": r22["pop_zip5"],
        "prime_award_summary_place_of_performance_county_fips_code": np.where(
            r22["pop_state"].isin(ST_TO_FIPS) & r22["pop_county_code"].notna(),
            r22["pop_state"].map(ST_TO_FIPS) + r22["pop_county_code"].fillna("").str.zfill(3), None
        ),
        "prime_award_summary_place_of_performance_cd_original": r22["download_prime_award_summary_place_of_performance_cd_original"],
        "prime_award_summary_place_of_performance_cd_current": r22["download_prime_award_summary_place_of_performance_cd_current"],
        "naics_code": r22["naics"],
        "product_or_service_code": r22["psc"],
        "extent_competed_code": r22["download_extent_competed_code"],
        "extent_competed": r22["download_extent_competed"],
        "type_of_set_aside_code": r22["download_type_of_set_aside_code"],
        "type_of_set_aside": r22["download_type_of_set_aside"],
        "local_area_set_aside_code": r22["download_local_area_set_aside_code"],
        "number_of_offers_received": r22["download_number_of_offers_received"],
        "fair_opportunity_limited_sources_code": r22["download_fair_opportunity_limited_sources_code"],
        "national_interest_action_code": None,
        "national_interest_action": None,
        "disaster_emergency_fund_codes": r22["def_codes"],
        "src_def22_26": 1,
    })

    # Combine & deduplicate: prefer fema_usfs / def12_21 first (they carry NIA codes!), then r22_aligned
    keys_fema = set(fema_usfs["contract_award_unique_key"])
    keys_def12 = set(def12_21["contract_award_unique_key"])
    keys_def22 = set(r22_aligned["contract_award_unique_key"])

    df = pd.concat([fema_usfs, def12_21, r22_aligned], ignore_index=True)
    df = df.drop_duplicates("contract_award_unique_key", keep="first").reset_index(drop=True)
    df["src_fema_usfs"] = df["contract_award_unique_key"].isin(keys_fema).astype(int)
    df["src_def12_21"] = df["contract_award_unique_key"].isin(keys_def12).astype(int)
    df["src_def22_26"] = df["contract_award_unique_key"].isin(keys_def22).astype(int)

    # Clean core numeric/date columns
    df["award_amount"] = pd.to_numeric(df["total_obligated_amount"], errors="coerce")
    df["award_date"] = pd.to_datetime(df["award_base_action_date"].str[:10], errors="coerce")
    df["fy"] = np.where(df["award_date"].dt.month >= 10, df["award_date"].dt.year + 1, df["award_date"].dt.year)
    # Keep strict FY2012-FY2026 & $250k-$25M
    df = df[(df["fy"] >= 2012) & (df["fy"] <= 2026) & (df["award_amount"] >= 250000) & (df["award_amount"] <= 25000000)].copy().reset_index(drop=True)
    df["congress"] = congress_of_series(df["award_date"]).astype(int)
    df["pres_party_exact"] = np.where(
        df["award_date"] < "2017-01-20", "D",
        np.where(df["award_date"] < "2021-01-20", "R",
                 np.where(df["award_date"] < "2025-01-20", "D", "R"))
    )

    # Harmonization flags
    def_sets = df["disaster_emergency_fund_codes"].map(parse_def_codes)
    df["def_primary"] = def_sets.map(classify_def_primary)
    df["in_fema_usfs_15yr"] = df["awarding_sub_agency_name"].isin(["Federal Emergency Management Agency", "Forest Service"]).astype(int)
    nia = df["national_interest_action_code"].fillna("").str.strip().str.upper()
    df["in_nia_emergency"] = ((nia != "") & (nia != "NONE")).astype(int)
    df["in_def_panel"] = ((df["src_def12_21"] == 1) | (df["src_def22_26"] == 1)).astype(int)
    df["in_def_fy20_26"] = ((df["in_def_panel"] == 1) & (df["fy"] >= 2020)).astype(int)
    df["in_core_15yr"] = (
        (df["in_fema_usfs_15yr"] == 1) |
        (df["def_primary"].isin(["disaster_or_other_emergency_only", "wildfire_only", "mixed"]))
    ).astype(int)
    # Exclude COVID-only and IIJA-only from core even if awarded by FEMA/USFS? Keep explicit sub-flags:
    df["in_core_15yr_excl_covid_iija"] = (
        (df["in_core_15yr"] == 1) & (~df["def_primary"].isin(["covid_only", "iija_only", "ukraine_only"]))
    ).astype(int)

    # Discretion measures (all 3 side by side!)
    ec = df["extent_competed_code"].fillna("").str.strip().str.upper()
    df["disc_strict"] = ec.isin(["B", "C", "G"]).astype(int)
    fo = df["fair_opportunity_limited_sources_code"].fillna("").str.strip().str.upper()
    is_order = df["award_type"].isin(["DELIVERY ORDER", "BPA CALL"])
    df["is_order"] = is_order.astype(int)
    df["disc_fair_opp"] = (is_order & fo.isin(["CSA", "ONE", "FOO", "OSA", "URG", "SS", "MG", "LSRC"])).astype(int)
    df["disc_broad"] = ((df["disc_strict"] == 1) | (df["disc_fair_opp"] == 1)).astype(int)
    offers = pd.to_numeric(df["number_of_offers_received"], errors="coerce")
    df["offers_reported"] = offers.notna().astype(int)
    df["disc_single_offer"] = np.where(offers.notna(), (offers == 1).astype(float), np.nan)
    df["local_area_set_aside"] = (df["local_area_set_aside_code"] == "Y").astype(int)
    df["naics2"] = df["naics_code"].fillna("").str[:2]

    # Clean ZIP5 & County FIPS
    df["pop_zip5"] = norm_zip5(df["primary_place_of_performance_zip_4"])
    df["rcpt_zip5"] = norm_zip5(df["recipient_zip_4_code"])
    df["pop_cfips"] = norm_cfips(df["prime_award_summary_place_of_performance_county_fips_code"])
    df["rcpt_cfips"] = norm_cfips(df["prime_award_summary_recipient_county_fips_code"])
    df["pop_state"] = df["primary_place_of_performance_state_code"]
    df["rcpt_state"] = df["recipient_state_code"]

    # Redistricting-safe district assignment (112th-119th)
    zmap = pd.read_parquet(OUT / "zcta_cd_112_119.parquet")
    cmap = pd.read_parquet(OUT / "county_cd_crosswalk_112_119.parquet")
    cmap_single = cmap[(cmap["is_primary"] == 1) & (cmap["is_split_county"] == 0)][["cfips", "congress", "cd"]]
    gmap = pd.read_parquet(OUT / "rcpt_geocode_cd_112_119.parquet").drop_duplicates(["rcpt_addr1", "rcpt_city", "rcpt_state", "rcpt_zip5", "congress"])
    members = pd.read_parquet(OUT / "house_members_112_119.parquet")
    valid_cd_set = set(zip(members["congress"], members["cd"]))

    # PoP clean CD
    df = df.merge(zmap.rename(columns={"zcta": "pop_zip5", "cd": "pop_cd_zcta"}), on=["pop_zip5", "congress"], how="left")
    df = df.merge(cmap_single.rename(columns={"cfips": "pop_cfips", "cd": "pop_cd_cnty"}), on=["pop_cfips", "congress"], how="left")
    # Ensure ZCTA state matches award state
    pop_z_ok = np.where(df["pop_cd_zcta"].notna() & (df["pop_cd_zcta"].str[:2] == df["pop_state"]), df["pop_cd_zcta"], None)
    pop_c_ok = np.where(df["pop_cd_cnty"].notna() & (df["pop_cd_cnty"].str[:2] == df["pop_state"]), df["pop_cd_cnty"], None)
    pop_orig_norm = [norm_cd_str(x, cg) for x, cg in zip(df["prime_award_summary_place_of_performance_cd_original"], df["congress"])]
    pop_orig_ok = [c if (c is not None and (cg, c) in valid_cd_set and c[:2] == st) else None
                   for c, cg, st in zip(pop_orig_norm, df["congress"], df["pop_state"])]
    df["pop_cd_clean"] = pd.Series(pop_z_ok).combine_first(pd.Series(pop_c_ok)).combine_first(pd.Series(pop_orig_ok))
    df["pop_cd_source"] = np.where(pd.Series(pop_z_ok).notna(), "zcta_crosswalk",
                          np.where(pd.Series(pop_c_ok).notna(), "single_cd_county",
                          np.where(pd.Series(pop_orig_ok).notna(), "usaspending_pop_orig_validated", "unassigned")))

    # Recipient clean CD (NEVER uses corrupted usaspending original!)
    df = df.merge(
        gmap.rename(columns={"rcpt_addr1": "recipient_address_line_1", "rcpt_city": "recipient_city_name",
                             "rcpt_state": "rcpt_state", "cd": "rcp_cd_geo"}),
        on=["recipient_address_line_1", "recipient_city_name", "rcpt_state", "rcpt_zip5", "congress"], how="left"
    )
    df = df.merge(zmap.rename(columns={"zcta": "rcpt_zip5", "cd": "rcp_cd_zcta"}), on=["rcpt_zip5", "congress"], how="left")
    df = df.merge(cmap_single.rename(columns={"cfips": "rcpt_cfips", "cd": "rcp_cd_cnty"}), on=["rcpt_cfips", "congress"], how="left")
    rcp_g_ok = np.where(df["rcp_cd_geo"].notna() & (df["rcp_cd_geo"].str[:2] == df["rcpt_state"]), df["rcp_cd_geo"], None)
    rcp_z_ok = np.where(df["rcp_cd_zcta"].notna() & (df["rcp_cd_zcta"].str[:2] == df["rcpt_state"]), df["rcp_cd_zcta"], None)
    rcp_c_ok = np.where(df["rcp_cd_cnty"].notna() & (df["rcp_cd_cnty"].str[:2] == df["rcpt_state"]), df["rcp_cd_cnty"], None)
    rcp_curr_norm = [norm_cd_str(x, cg) for x, cg in zip(df["prime_award_summary_recipient_cd_current"], df["congress"])]
    rcp_curr_ok = [c if (c is not None and cg >= 118 and (cg, c) in valid_cd_set and c[:2] == st) else None
                   for c, cg, st in zip(rcp_curr_norm, df["congress"], df["rcpt_state"])]
    df["rcp_cd_clean"] = pd.Series(rcp_g_ok).combine_first(pd.Series(rcp_z_ok)).combine_first(pd.Series(rcp_c_ok)).combine_first(pd.Series(rcp_curr_ok))
    df["rcp_cd_source"] = np.where(pd.Series(rcp_g_ok).notna(), "geocode_exact",
                          np.where(pd.Series(rcp_z_ok).notna(), "zcta_crosswalk",
                          np.where(pd.Series(rcp_c_ok).notna(), "single_cd_county",
                          np.where(pd.Series(rcp_curr_ok).notna(), "usaspending_rcp_curr_118_119", "unassigned"))))

    # Cross-district leakage flags
    both = df["pop_cd_clean"].notna() & df["rcp_cd_clean"].notna()
    df["cross_district"] = np.where(both, (df["pop_cd_clean"] != df["rcp_cd_clean"]).astype(float), np.nan)
    df["cross_state"] = np.where(both, (df["pop_state"] != df["rcpt_state"]).astype(float), np.nan)

    # Merge political & committee attributes for BOTH PoP and Recipient districts
    pol_cols = ["congress", "cd", "party", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS", "HSSM",
                "any_key_comm", "any_key_comm_plus_sm", "comm_leader", "seniority_terms",
                "dem_margin", "abs_margin", "contested_2p"]
    mp = members[pol_cols].copy()
    df = df.merge(mp.rename(columns={c: f"pop_{c}" for c in pol_cols if c != "congress"}),
                  left_on=["congress", "pop_cd_clean"], right_on=["congress", "pop_cd"], how="left")
    df = df.merge(mp.rename(columns={c: f"rcp_{c}" for c in pol_cols if c != "congress"}),
                  left_on=["congress", "rcp_cd_clean"], right_on=["congress", "rcp_cd"], how="left")
    # Exact-date presidential alignment (handles Jan 3–19 transition periods accurately!)
    df["pop_pres_aligned"] = np.where(df["pop_party"].notna(), (df["pop_party"] == df["pres_party_exact"]).astype(float), np.nan)
    df["rcp_pres_aligned"] = np.where(df["rcp_party"].notna(), (df["rcp_party"] == df["pres_party_exact"]).astype(float), np.nan)

    # Drop temporary merge columns
    df = df.drop(columns=["pop_cd_zcta", "pop_cd_cnty", "rcp_cd_geo", "rcp_cd_zcta", "rcp_cd_cnty", "pop_cd", "rcp_cd"])
    df.to_parquet(OUT / "master_awards_fy2012_fy2026.parquet", index=False)

    audit = {
        "total_dedup_awards": int(len(df)),
        "total_dollars_billions": round(float(df["award_amount"].sum()) / 1e9, 3),
        "by_fy": {str(k): int(v) for k, v in df.groupby("fy").size().items()},
        "by_congress": {str(k): int(v) for k, v in df.groupby("congress").size().items()},
        "sample_flags": {
            "in_fema_usfs_15yr": int(df["in_fema_usfs_15yr"].sum()),
            "in_nia_emergency": int(df["in_nia_emergency"].sum()),
            "in_def_panel": int(df["in_def_panel"].sum()),
            "in_def_fy20_26": int(df["in_def_fy20_26"].sum()),
            "in_core_15yr_excl_covid_iija": int(df["in_core_15yr_excl_covid_iija"].sum()),
        },
        "def_primary_counts": {k: int(v) for k, v in df["def_primary"].value_counts().items()},
        "fema_usfs_by_fy": {str(k): int(v) for k, v in df[df["in_fema_usfs_15yr"]==1].groupby("fy").size().items()},
        "nia_top10": {str(k): int(v) for k, v in df.loc[df["in_nia_emergency"]==1, "national_interest_action"].value_counts().head(10).items()},
        "pop_cd_source": {k: int(v) for k, v in df["pop_cd_source"].value_counts().items()},
        "rcp_cd_source": {k: int(v) for k, v in df["rcp_cd_source"].value_counts().items()},
        "pop_cd_clean_share": round(float(df["pop_cd_clean"].notna().mean()), 4),
        "rcp_cd_clean_share": round(float(df["rcp_cd_clean"].notna().mean()), 4),
        "cross_district_share_all": round(float(df["cross_district"].mean()), 4),
        "cross_district_share_fema_usfs": round(float(df.loc[df["in_fema_usfs_15yr"]==1, "cross_district"].mean()), 4),
        "discretion_shares_all": {
            "disc_strict": round(float(df["disc_strict"].mean()), 4),
            "disc_broad": round(float(df["disc_broad"].mean()), 4),
            "disc_single_offer_of_reported": round(float(df["disc_single_offer"].mean()), 4),
            "is_order": round(float(df["is_order"].mean()), 4),
        },
    }
    (OUT / "07_master_panel_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
