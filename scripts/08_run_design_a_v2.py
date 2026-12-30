#!/usr/bin/env python3
"""
Design A v2 (District Fixed Effects) incorporating the final data and specification adjustments:
  - Mid-decade court-redrawn map eras (NC/VA/FL 115th, PA 116th, NC 117th)
  - Explicit documentation of FY2012 singleton drop + State-FE sensitivity retaining FY2012
  - Clean panels: fema_usfs_15yr, fema_only_15yr, usfs_only_15yr, fema_usfs_disaster_coded,
    fema_usfs_nondisaster, core_15yr_no_covid, mixed_covid_only, def_fy20_26_all, covid_only_v2, iija_only_v2
  - Three outcomes: log(1+dollars), extensive margin (any_award), and PPML (Poisson on dollar levels)
  - Both district-clustered and state-clustered SEs, 95% CIs, 80% MDEs, TOST bounds (±0.10, ±0.25, ±0.50),
    Benjamini-Hochberg q-values, pre-FY2021 ZCTA vs post-FY2021 geocode split,
    and state-level governor/Senate/swing-state political actors.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"


def map_era_v2(row):
    c = int(row["congress"])
    st = str(row["state"])
    if c == 112:
        return "112"
    if c >= 118:
        # 118-119 redrawn states: AL, GA, LA, NC, NY
        if c == 119 and st in {"AL", "GA", "LA", "NC", "NY"}:
            return "119_redraw"
        return "118_119"
    # 113-117 with mid-decade court redraws
    if st in {"NC", "VA", "FL"} and c >= 115:
        if st == "NC" and c == 117:
            return "117_NC_redraw"
        return "115_117_redraw"
    if st == "PA" and c >= 116:
        return "116_117_PA_redraw"
    return "113_117"


def tost_p(b, se, delta):
    if se <= 0 or not np.isfinite(se):
        return np.nan
    # Two one-sided tests: H0: b <= -delta and H0: b >= +delta
    p1 = 1.0 - stats.norm.cdf((b + delta) / se)
    p2 = stats.norm.cdf((b - delta) / se)
    return float(max(p1, p2))


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[order[i]] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


def demean_twoway(M, ent, tim, n_iter=35):
    M = M.copy()
    n_e = int(ent.max()) + 1
    n_t = int(tim.max()) + 1
    cnt_e = np.bincount(ent, minlength=n_e).astype(float)
    cnt_t = np.bincount(tim, minlength=n_t).astype(float)
    for _ in range(n_iter):
        for j in range(M.shape[1]):
            se = np.bincount(ent, weights=M[:, j], minlength=n_e)
            M[:, j] -= (se / np.maximum(cnt_e, 1.0))[ent]
            st = np.bincount(tim, weights=M[:, j], minlength=n_t)
            M[:, j] -= (st / np.maximum(cnt_t, 1.0))[tim]
    return M


def run_twfe(df, y_col, x_cols, entity_col, time_col, cluster_col, drop_singletons=True):
    cols = list(dict.fromkeys([y_col, entity_col, time_col, cluster_col] + x_cols))
    sub = df[cols].dropna().copy()
    n_before = len(sub)
    if drop_singletons:
        vc = sub[entity_col].value_counts()
        keep = vc[vc > 1].index
        sub = sub[sub[entity_col].isin(keep)].copy()
    n_dropped = n_before - len(sub)
    M = sub[[y_col] + x_cols].to_numpy(dtype=float)
    ent = sub[entity_col].astype("category").cat.codes.to_numpy()
    tim = sub[time_col].astype("category").cat.codes.to_numpy()
    Md = demean_twoway(M, ent, tim)
    y = Md[:, 0]
    X = Md[:, 1:]
    # Drop zero-variance regressors after demeaning
    keep_x = [i for i in range(X.shape[1]) if np.std(X[:, i]) > 1e-10]
    X_use = X[:, keep_x]
    names_use = [x_cols[i] for i in keep_x]
    mod = sm.OLS(y, X_use).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()})
    res = {
        "n_obs": int(len(sub)),
        "n_singletons_dropped": int(n_dropped),
        "n_clusters": int(sub[cluster_col].nunique()),
        "y_mean": round(float(sub[y_col].mean()), 4),
        "zero_share": round(float((sub[y_col] == 0).mean()), 4),
        "coefs": {},
    }
    for i, c in enumerate(names_use):
        b = float(mod.params[i])
        se = float(mod.bse[i])
        p = float(mod.pvalues[i])
        res["coefs"][c] = {
            "b": round(b, 4),
            "se": round(se, 4),
            "p": round(p, 4),
            "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
            "mde80": round(2.8 * se, 4),
            "tost_p_10": round(tost_p(b, se, 0.10), 4),
            "tost_p_25": round(tost_p(b, se, 0.25), 4),
            "tost_p_50": round(tost_p(b, se, 0.50), 4),
        }
    return res


def run_ppml_state_fe(df, y_col, x_cols, state_col, time_col, cluster_col):
    # Poisson PML on dollar levels ($M) with State FE + FY FE (fast, numerically stable, retains FY2012!)
    cols = list(dict.fromkeys([y_col, state_col, time_col, cluster_col] + x_cols))
    sub = df[cols].dropna().copy()
    sub["y_m"] = sub[y_col].clip(lower=0) / 1e6
    X = pd.concat([
        sub[x_cols].reset_index(drop=True),
        pd.get_dummies(sub[state_col].reset_index(drop=True), prefix="st", drop_first=True, dtype=float),
        pd.get_dummies(sub[time_col].reset_index(drop=True), prefix="fy", drop_first=True, dtype=float),
    ], axis=1)
    X = sm.add_constant(X)
    glm = sm.GLM(sub["y_m"].to_numpy(dtype=float), X.to_numpy(dtype=float), family=sm.families.Poisson())
    fit = glm.fit(maxiter=100, cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()})
    res = {"n_obs": int(len(sub)), "n_clusters": int(sub[cluster_col].nunique()), "y_mean_M": round(float(sub["y_m"].mean()), 4), "coefs": {}}
    for i, c in enumerate(x_cols):
        idx = i + 1  # after const
        b = float(fit.params[idx])
        se = float(fit.bse[idx])
        p = float(fit.pvalues[idx])
        res["coefs"][c] = {
            "b": round(b, 4), "se": round(se, 4), "p": round(p, 4),
            "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
            "mde80": round(2.8 * se, 4),
            "tost_p_25": round(tost_p(b, se, 0.25), 4),
            "tost_p_50": round(tost_p(b, se, 0.50), 4),
        }
    return res


def build_district_fy_backbone():
    hm = pd.read_parquet(OUT / "house_members_112_119.parquet").copy()
    # Map FY -> primary Congress for district-FY panel (FY12->112, FY13-14->113, FY15-16->114, ..., FY25-26->119)
    fy_rows = []
    for fy in range(2012, 2027):
        cong = 112 if fy == 2012 else 113 + (fy - 2013) // 2
        pp = "D" if (2012 <= fy <= 2016 or 2021 <= fy <= 2024) else "R"
        sub = hm[hm["congress"] == cong].copy()
        sub["fy"] = fy
        sub["pres_party_fy"] = pp
        sub["pres_aligned_fy"] = np.where(sub["party"].isin(["D", "R"]), (sub["party"] == pp).astype(float), 0.0)
        fy_rows.append(sub)
    panel = pd.concat(fy_rows, ignore_index=True)
    panel["state"] = panel["cd"].str[:2]
    panel["era_v2"] = panel.apply(map_era_v2, axis=1)
    panel["cd_era_v2"] = panel["cd"] + "_" + panel["era_v2"]

    # Area-weighted FEMA disaster need by (cd, fy)
    xw = pd.read_parquet(OUT / "county_cd_crosswalk_112_119.parquet")
    fema = pd.read_parquet(OUT / "fema_county_fy_2012_2026.parquet")
    fema["cong_fy"] = np.where(fema["fy"] == 2012, 112, 113 + (fema["fy"] - 2013) // 2)
    fx = fema.merge(xw, left_on=["cfips", "cong_fy"], right_on=["cfips", "congress"], how="inner")
    fx["w_dr"] = fx["any_dr"] * fx["area_share"]
    fx["w_pa2"] = fx["pa_fed_2yr"] * fx["area_share"]
    f_cd = fx.groupby(["cd", "fy"]).agg(fema_dr_decl=("w_dr", "sum"), fema_pa_2yr=("w_pa2", "sum")).reset_index()
    f_cd["log_fema_pa_2yr"] = np.log1p(f_cd["fema_pa_2yr"].clip(lower=0))
    panel = panel.merge(f_cd, on=["cd", "fy"], how="left")
    panel["fema_dr_decl"] = panel["fema_dr_decl"].fillna(0.0)
    panel["log_fema_pa_2yr"] = panel["log_fema_pa_2yr"].fillna(0.0)

    # Merge state-level politics (governor, Senate, swing state)
    sp = pd.read_parquet(OUT / "state_politics_fy2012_fy2026.parquet")
    panel = panel.merge(sp[["state", "fy", "gov_pres_aligned", "sen_aligned_share", "is_swing_state_5pp", "pres_won_state"]], on=["state", "fy"], how="left")
    return panel


def main():
    aw = pd.read_parquet(OUT / "master_awards_fy2012_fy2026_v2.parquet")
    panel = build_district_fy_backbone()

    samples = {
        "fema_usfs_15yr": (aw["in_fema_usfs_15yr"] == 1, (2012, 2026)),
        "fema_only_15yr": (aw["in_fema_only_15yr"] == 1, (2012, 2026)),
        "usfs_only_15yr": (aw["in_usfs_only_15yr"] == 1, (2012, 2026)),
        "fema_usfs_disaster_coded": (aw["in_fema_usfs_disaster_coded"] == 1, (2012, 2026)),
        "fema_usfs_nondisaster": (aw["in_fema_usfs_nondisaster"] == 1, (2012, 2026)),
        "core_15yr_no_covid": (aw["in_core_15yr_no_covid"] == 1, (2012, 2026)),
        "mixed_covid_only": (aw["in_mixed_covid_only"] == 1, (2020, 2026)),
        "def_fy20_26_all": (aw["in_def_fy20_26"] == 1, (2020, 2026)),
        "covid_only_v2": (aw["in_covid_only_v2"] == 1, (2020, 2026)),
        "iija_only_v2": (aw["in_iija_only_v2"] == 1, (2022, 2026)),
    }

    x_base = ["pres_aligned_fy", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS", "HSSM", "comm_leader", "seniority_terms", "fema_dr_decl", "log_fema_pa_2yr"]
    x_state_pol = x_base + ["gov_pres_aligned", "sen_aligned_share", "is_swing_state_5pp"]

    all_res = {"models": {}, "pre_post_2021_geo_check": {}, "state_pol_models": {}, "fy2012_state_fe_check": {}}
    table_rows = []

    for sname, (mask, (y0, y1)) in samples.items():
        sub_aw = aw[mask].copy()
        all_res["models"][sname] = {}
        for side, cd_col in [("pop", "pop_cd_clean"), ("rcp", "rcp_cd_clean")]:
            agg = sub_aw.groupby([cd_col, "fy"]).agg(
                dol_all=("award_amount", "sum"),
                dol_strict=("award_amount", lambda s: s[sub_aw.loc[s.index, "disc_strict"] == 1].sum()),
                dol_broad=("award_amount", lambda s: s[sub_aw.loc[s.index, "disc_broad"] == 1].sum()),
                n_awards=("award_amount", "size"),
            ).reset_index().rename(columns={cd_col: "cd"})
            df_p = panel[(panel["fy"] >= y0) & (panel["fy"] <= y1)].merge(agg, on=["cd", "fy"], how="left")
            for c in ["dol_all", "dol_strict", "dol_broad", "n_awards"]:
                df_p[c] = df_p[c].fillna(0.0)
            df_p["log_dol"] = np.log1p(df_p["dol_all"].clip(lower=0))
            df_p["log_dol_strict"] = np.log1p(df_p["dol_strict"].clip(lower=0))
            df_p["any_award"] = (df_p["n_awards"] > 0).astype(float)

            m_dist = run_twfe(df_p, "log_dol", x_base, "cd_era_v2", "fy", "cd_era_v2")
            m_state = run_twfe(df_p, "log_dol", x_base, "cd_era_v2", "fy", "state")
            m_any = run_twfe(df_p, "any_award", x_base, "cd_era_v2", "fy", "cd_era_v2")
            m_strict = run_twfe(df_p, "log_dol_strict", x_base, "cd_era_v2", "fy", "cd_era_v2")
            m_ppml = run_ppml_state_fe(df_p, "dol_all", x_base, "state", "fy", "state") if sname in {"fema_usfs_15yr", "fema_only_15yr", "usfs_only_15yr", "core_15yr_no_covid", "fema_usfs_disaster_coded"} else None

            all_res["models"][sname][side] = {
                "log_dol_dist_cl": m_dist,
                "log_dol_state_cl": m_state,
                "any_award": m_any,
                "log_dol_strict": m_strict,
                "ppml_state_fe": m_ppml,
            }

            # State-level political actors + FY2012-retaining State FE check for headline panels
            if sname in {"fema_usfs_15yr", "fema_only_15yr", "usfs_only_15yr", "core_15yr_no_covid"}:
                all_res["state_pol_models"][f"{sname}_{side}"] = run_twfe(df_p, "log_dol", x_state_pol, "cd_era_v2", "fy", "state")
                all_res["fy2012_state_fe_check"][f"{sname}_{side}"] = run_twfe(df_p, "log_dol", x_base, "state", "fy", "state", drop_singletons=False)

            # Pre-FY2021 vs Post-FY2021 Recipient geocode sensitivity
            if side == "rcp" and sname in {"fema_usfs_15yr", "core_15yr_no_covid"}:
                all_res["pre_post_2021_geo_check"][f"{sname}_pre2021"] = run_twfe(df_p[df_p["fy"] <= 2020], "log_dol", x_base, "cd_era_v2", "fy", "cd_era_v2")
                all_res["pre_post_2021_geo_check"][f"{sname}_post2021"] = run_twfe(df_p[df_p["fy"] >= 2021], "log_dol", x_base, "cd_era_v2", "fy", "cd_era_v2")

            for v in ["pres_aligned_fy", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS", "log_fema_pa_2yr"]:
                if v in m_dist["coefs"]:
                    c = m_dist["coefs"][v]
                    cs = m_state["coefs"].get(v, {})
                    ca = m_any["coefs"].get(v, {})
                    table_rows.append({
                        "sample": sname, "side": side, "var": v,
                        "n_obs": m_dist["n_obs"], "singletons_dropped": m_dist["n_singletons_dropped"],
                        "b": c["b"], "se_dist": c["se"], "p_dist": c["p"],
                        "se_state": cs.get("se"), "p_state": cs.get("p"),
                        "ci95_lo": c["ci95"][0], "ci95_hi": c["ci95"][1],
                        "mde80": c["mde80"], "tost_p_25": c["tost_p_25"], "tost_p_50": c["tost_p_50"],
                        "any_b": ca.get("b"), "any_p": ca.get("p"),
                    })

    # Benjamini-Hochberg q-values across headline political tests (6 political vars × headline panels)
    tdf = pd.DataFrame(table_rows)
    pol_mask = tdf["var"].isin(["pres_aligned_fy", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS"]) & tdf["sample"].isin(["fema_usfs_15yr", "fema_only_15yr", "usfs_only_15yr", "fema_usfs_disaster_coded", "core_15yr_no_covid"])
    tdf["bh_q_dist"] = np.nan
    tdf.loc[pol_mask, "bh_q_dist"] = np.round(bh_adjust(tdf.loc[pol_mask, "p_dist"].to_numpy()), 4)
    tdf.to_csv(OUT / "08_design_a_v2_table.csv", index=False)
    with open(OUT / "08_design_a_v2_results.json", "w") as f:
        json.dump(all_res, f, indent=2)

    # Compact headline printout
    print("=== DESIGN A v2 HEADLINE (pres_aligned_fy, log_dol) ===")
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "usfs_only_15yr", "fema_usfs_disaster_coded", "fema_usfs_nondisaster", "core_15yr_no_covid", "mixed_covid_only"]:
        for side in ["pop", "rcp"]:
            m = all_res["models"][sname][side]["log_dol_dist_cl"]
            ms = all_res["models"][sname][side]["log_dol_state_cl"]
            ma = all_res["models"][sname][side]["any_award"]
            mp = all_res["models"][sname][side]["ppml_state_fe"]
            c = m["coefs"]["pres_aligned_fy"]
            cs = ms["coefs"]["pres_aligned_fy"]
            ca = ma["coefs"]["pres_aligned_fy"]
            pp_s = f" | PPML={mp['coefs']['pres_aligned_fy']['b']:+.3f}(p={mp['coefs']['pres_aligned_fy']['p']:.3f})" if mp else ""
            print(f"  {sname:25s} {side.upper()} N={m['n_obs']:4d}(drop={m['n_singletons_dropped']:3d}) b={c['b']:+.3f} [CI {c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}] p_d={c['p']:.3f} p_st={cs['p']:.3f} MDE80={c['mde80']:.2f} TOST50={c['tost_p_50']:.3f} | any={ca['b']:+.3f}(p={ca['p']:.3f}){pp_s}")

    print("=== DESIGN A v2 STATE POLITICAL ACTORS (core_15yr_no_covid & fema_only_15yr) ===")
    for k in ["core_15yr_no_covid_pop", "core_15yr_no_covid_rcp", "fema_only_15yr_pop", "fema_only_15yr_rcp"]:
        cf = all_res["state_pol_models"][k]["coefs"]
        line = " | ".join(f"{v}={cf[v]['b']:+.3f}(p={cf[v]['p']:.3f},MDE={cf[v]['mde80']:.2f})" for v in ["pres_aligned_fy", "gov_pres_aligned", "sen_aligned_share", "is_swing_state_5pp"])
        print(f"  {k:24s}: {line}")

    print("=== PRE-2021 vs POST-2021 GEOCODE ROBUSTNESS (RCP) ===")
    for k, m in all_res["pre_post_2021_geo_check"].items():
        c = m["coefs"]["pres_aligned_fy"]
        print(f"  {k:28s} N={m['n_obs']:4d} b={c['b']:+.3f} SE={c['se']:.3f} p={c['p']:.3f} MDE80={c['mde80']:.2f}")


if __name__ == "__main__":
    main()
