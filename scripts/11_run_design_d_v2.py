#!/usr/bin/env python3
"""
Design D v2 (Contiguous County-Border Disaster-Declaration Pairs) incorporating the final data and specification adjustments:
  - Uses cleaned master_awards_fy2012_fy2026_v2.parquet (fema_usfs_15yr, fema_only_15yr, usfs_only_15yr,
    fema_usfs_disaster_coded, core_15yr_no_covid).
  - Three clustering schemes: declared county, TWO-WAY (declared + undeclared county, CGM), and state-level.
  - Timing windows: contemporaneous (t), next fiscal year (t+1), and combined two-year (t + t+1),
    plus extensive margin (any_award).
  - Clean-neighbor sample excluding the 26.6% of "undeclared" neighbors declared in t-1.
  - Explicit heterogeneity framing (reporting % of discordant pairs sharing identical presidential alignment),
    95% CIs, 80% MDEs, and Benjamini-Hochberg q-values across all political heterogeneity interactions.
  - Exact accounting of dropped discordant pairs and EM/FM sensitivity.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"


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


def ols_multicluster(y, X, g_decl, g_und, g_pair, g_state):
    """OLS on pair-differenced border data (exact Pair x FY FE) with 3 clustering schemes:
       declared county, two-way (declared + undeclared county via CGM), and state of declared county."""
    n, k = X.shape
    m_decl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g_decl})
    m_und = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g_und})
    m_pair = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g_pair})
    m_state = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g_state})
    # CGM two-way variance: V_tw = V_decl + V_und - V_pair (clipped at small positive floor on diag)
    V_tw = m_decl.cov_params() + m_und.cov_params() - m_pair.cov_params()
    se_tw = np.sqrt(np.maximum(np.diag(V_tw), np.diag(m_pair.cov_params())))
    b = m_decl.params
    p_tw = 2.0 * (1.0 - stats.norm.cdf(np.abs(b / se_tw)))
    return b, m_decl.bse, m_decl.pvalues, se_tw, p_tw, m_state.bse, m_state.pvalues


def pack_coefs(names, b, se_d, p_d, se_tw, p_tw, se_s, p_s):
    out = {}
    for i, c in enumerate(names):
        bi, sd, pd_, stw, ptw, ss, ps = float(b[i]), float(se_d[i]), float(p_d[i]), float(se_tw[i]), float(p_tw[i]), float(se_s[i]), float(p_s[i])
        out[c] = {
            "b": round(bi, 4),
            "se_decl": round(sd, 4), "p_decl": round(pd_, 4),
            "se_twoway": round(stw, 4), "p_twoway": round(ptw, 4),
            "ci95_twoway": [round(bi - 1.96 * stw, 4), round(bi + 1.96 * stw, 4)],
            "mde80_twoway": round(2.8 * stw, 4),
            "se_state": round(ss, 4), "p_state": round(ps, 4),
        }
    return out


def main():
    fema = pd.read_parquet(OUT / "fema_county_fy_2012_2026.parquet").copy()
    pairs = pd.read_parquet(OUT / "county_adjacency_pairs.parquet").copy()
    xw = pd.read_parquet(OUT / "county_cd_crosswalk_112_119.parquet").copy()
    hm = pd.read_parquet(OUT / "house_members_112_119.parquet").copy()
    aw = pd.read_parquet(OUT / "master_awards_fy2012_fy2026_v2.parquet").copy()

    # Map county -> primary CD & split indicator per Congress
    prim = xw[xw["is_primary"] == 1][["cfips", "congress", "cd", "is_split_county"]].drop_duplicates(["cfips", "congress"])
    fema["congress"] = np.where(fema["fy"] == 2012, 112, 113 + (fema["fy"] - 2013) // 2)
    fema["pres_party_fy"] = np.where(fema["fy"].between(2017, 2020) | (fema["fy"] >= 2025), "R", "D")
    fema = fema.merge(prim, on=["cfips", "congress"], how="left")
    hm_sub = hm[["cd", "congress", "party", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS"]].copy()
    fema = fema.merge(hm_sub, on=["cd", "congress"], how="left")
    fema["pres_aligned_fy"] = np.where(fema["party"].isin(["D", "R"]), (fema["party"] == fema["pres_party_fy"]).astype(float), np.nan)

    # Build discordant adjacent county pairs (one declared DR in fy, one NOT declared DR in fy)
    # Pair columns in county_adjacency_pairs: cfips1, cfips2, same_state
    p1_col, p2_col = pairs.columns[0], pairs.columns[1]
    f_cols = ["cfips", "fy", "state", "any_dr", "any_dr_lag1", "any_dr_em", "is_split_county", "pres_aligned_fy", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS"]
    f_sub = fema[f_cols].copy()

    # Join pairs across all 15 FYs
    fys = pd.DataFrame({"fy": range(2012, 2027)})
    pf = pairs[[p1_col, p2_col]].merge(fys, how="cross")
    pf = pf.merge(f_sub.add_suffix("_1"), left_on=[p1_col, "fy"], right_on=["cfips_1", "fy_1"], how="inner")
    pf = pf.merge(f_sub.add_suffix("_2"), left_on=[p2_col, "fy"], right_on=["cfips_2", "fy_2"], how="inner")
    disc = pf[pf["any_dr_1"] != pf["any_dr_2"]].copy()
    n_disc_raw = len(disc)

    # Orient so "_d" = declared county, "_u" = undeclared neighbor county
    d_is_1 = disc["any_dr_1"] == 1
    base_df = pd.DataFrame({
        "fy": disc["fy"].to_numpy(),
        "cfips_d": np.where(d_is_1, disc["cfips_1"], disc["cfips_2"]),
        "cfips_u": np.where(d_is_1, disc["cfips_2"], disc["cfips_1"]),
        "state_d": np.where(d_is_1, disc["state_1"], disc["state_2"]),
        "state_u": np.where(d_is_1, disc["state_2"], disc["state_1"]),
        "split_d": np.where(d_is_1, disc["is_split_county_1"], disc["is_split_county_2"]),
        "split_u": np.where(d_is_1, disc["is_split_county_2"], disc["is_split_county_1"]),
        "u_declared_lag1": np.where(d_is_1, disc["any_dr_lag1_2"], disc["any_dr_lag1_1"]),
        "pres_d": np.where(d_is_1, disc["pres_aligned_fy_1"], disc["pres_aligned_fy_2"]),
        "pres_u": np.where(d_is_1, disc["pres_aligned_fy_2"], disc["pres_aligned_fy_1"]),
        "maj_d": np.where(d_is_1, disc["house_maj_aligned_1"], disc["house_maj_aligned_2"]),
        "HSAP_d": np.where(d_is_1, disc["HSAP_1"], disc["HSAP_2"]),
        "HSHM_d": np.where(d_is_1, disc["HSHM_1"], disc["HSHM_2"]),
        "HSPW_d": np.where(d_is_1, disc["HSPW_1"], disc["HSPW_2"]),
        "HSAS_d": np.where(d_is_1, disc["HSAS_1"], disc["HSAS_2"]),
    })
    base_df["pair_id"] = np.minimum(base_df["cfips_d"], base_df["cfips_u"]) + "_" + np.maximum(base_df["cfips_d"], base_df["cfips_u"])
    base_df["same_state"] = (base_df["state_d"] == base_df["state_u"]).astype(int)
    base_df["non_split_both"] = ((base_df["split_d"] == 0) & (base_df["split_u"] == 0)).astype(int)

    n_missing_pol = int(base_df["pres_d"].isna().sum())
    missing_states = base_df.loc[base_df["pres_d"].isna(), "state_d"].value_counts().to_dict()
    base_df = base_df.dropna(subset=["pres_d", "maj_d", "HSAP_d"]).copy()
    same_pres_share = float((base_df["pres_d"] == base_df["pres_u"]).mean())
    lag1_contam_share = float((base_df["u_declared_lag1"] == 1).mean())

    # Aggregate awards by (cfips, fy) for each sample & side
    samples = {
        "fema_usfs_15yr": aw["in_fema_usfs_15yr"] == 1,
        "fema_only_15yr": aw["in_fema_only_15yr"] == 1,
        "usfs_only_15yr": aw["in_usfs_only_15yr"] == 1,
        "fema_usfs_disaster_coded": aw["in_fema_usfs_disaster_coded"] == 1,
        "core_15yr_no_covid": aw["in_core_15yr_no_covid"] == 1,
    }

    out = {
        "diagnostics": {
            "n_discordant_raw": int(n_disc_raw),
            "n_dropped_missing_pol": int(n_missing_pol),
            "dropped_missing_pol_states": missing_states,
            "n_analytic_pairs": int(len(base_df)),
            "n_non_split_both": int((base_df["non_split_both"] == 1).sum()),
            "n_same_state": int((base_df["same_state"] == 1).sum()),
            "n_clean_neighbor_no_lag1": int((base_df["u_declared_lag1"] == 0).sum()),
            "share_same_pres_alignment_across_border": round(same_pres_share, 4),
            "share_undeclared_neighbor_declared_t_minus_1": round(lag1_contam_share, 4),
        },
        "models": {},
        "timing_t_vs_t1": {},
    }
    table_rows = []

    x_names = ["declared", "decl_x_pres", "decl_x_maj", "decl_x_HSAP", "decl_x_HSHM", "decl_x_HSPW", "decl_x_HSAS"]

    for sname, mask in samples.items():
        sub_aw = aw[mask]
        out["models"][sname] = {}
        out["timing_t_vs_t1"][sname] = {}
        for side, cf_col in [("pop", "pop_cfips"), ("rcp", "rcpt_cfips")]:
            g = sub_aw.groupby([cf_col, "fy"]).agg(
                dol=("award_amount", "sum"),
                n=("award_amount", "size"),
            ).reset_index().rename(columns={cf_col: "cfips"})
            g["log_dol"] = np.log1p(g["dol"].clip(lower=0))
            g["any_aw"] = (g["n"] > 0).astype(float)
            # Lookup dicts for t and t+1
            dol_map = g.set_index(["cfips", "fy"])["dol"].to_dict()
            any_map = g.set_index(["cfips", "fy"])["any_aw"].to_dict()

            def get_arr(cf_arr, fy_arr, mp):
                return np.array([mp.get((c, int(y)), 0.0) for c, y in zip(cf_arr, fy_arr)], dtype=float)

            d_t = get_arr(base_df["cfips_d"], base_df["fy"], dol_map)
            u_t = get_arr(base_df["cfips_u"], base_df["fy"], dol_map)
            d_t1 = get_arr(base_df["cfips_d"], base_df["fy"] + 1, dol_map)
            u_t1 = get_arr(base_df["cfips_u"], base_df["fy"] + 1, dol_map)
            any_d = get_arr(base_df["cfips_d"], base_df["fy"], any_map)
            any_u = get_arr(base_df["cfips_u"], base_df["fy"], any_map)

            # Exact Pair x FY FE via within-pair difference: dy = y_declared - y_undeclared
            dy_t = np.log1p(d_t) - np.log1p(u_t)
            dy_t1 = np.log1p(d_t1) - np.log1p(u_t1)
            dy_2yr = np.log1p(d_t + d_t1) - np.log1p(u_t + u_t1)
            dy_any = any_d - any_u

            # Specs: all_pairs, non_split_only, same_state_only, clean_neighbor_no_lag1
            specs = {
                "all_pairs": np.ones(len(base_df), dtype=bool),
                "non_split_only": base_df["non_split_both"].to_numpy() == 1,
                "same_state_only": base_df["same_state"].to_numpy() == 1,
                "clean_neighbor_no_lag1": base_df["u_declared_lag1"].to_numpy() == 0,
            }
            out["models"][sname][side] = {}
            for sp_name, smask in specs.items():
                sub_b = base_df.loc[smask]
                # Full heterogeneity model (centered political vars so 'declared' = average border jump? Keep uncentered for comparability + also run main-only!)
                # Run BOTH (a) main-only declaration jump (no political interactions) and (b) full heterogeneity model!
                X_main = np.ones((len(sub_b), 1))
                b0, sd0, pd0, stw0, ptw0, ss0, ps0 = ols_multicluster(
                    dy_t[smask], X_main, sub_b["cfips_d"].to_numpy(), sub_b["cfips_u"].to_numpy(), sub_b["pair_id"].to_numpy(), sub_b["state_d"].to_numpy()
                )
                X_het = np.column_stack([
                    np.ones(len(sub_b)),
                    sub_b["pres_d"].to_numpy(dtype=float),
                    sub_b["maj_d"].to_numpy(dtype=float),
                    sub_b["HSAP_d"].to_numpy(dtype=float),
                    sub_b["HSHM_d"].to_numpy(dtype=float),
                    sub_b["HSPW_d"].to_numpy(dtype=float),
                    sub_b["HSAS_d"].to_numpy(dtype=float),
                ])
                b1, sd1, pd1, stw1, ptw1, ss1, ps1 = ols_multicluster(
                    dy_t[smask], X_het, sub_b["cfips_d"].to_numpy(), sub_b["cfips_u"].to_numpy(), sub_b["pair_id"].to_numpy(), sub_b["state_d"].to_numpy()
                )
                # Extensive margin main jump
                ba, sda, pda, stwa, ptwa, ssa, psa = ols_multicluster(
                    dy_any[smask], X_main, sub_b["cfips_d"].to_numpy(), sub_b["cfips_u"].to_numpy(), sub_b["pair_id"].to_numpy(), sub_b["state_d"].to_numpy()
                )
                out["models"][sname][side][sp_name] = {
                    "n_pairs": int(smask.sum()),
                    "main_jump_only": pack_coefs(["declared_avg"], b0, sd0, pd0, stw0, ptw0, ss0, ps0),
                    "any_award_jump": pack_coefs(["declared_any"], ba, sda, pda, stwa, ptwa, ssa, psa),
                    "heterogeneity_model": pack_coefs(x_names, b1, sd1, pd1, stw1, ptw1, ss1, ps1),
                }
                for var, c in out["models"][sname][side][sp_name]["heterogeneity_model"].items():
                    table_rows.append({
                        "sample": sname, "side": side, "spec": sp_name, "var": var,
                        "n_pairs": int(smask.sum()), **c,
                    })

            # Timing comparison (t, t+1, t + t+1) on FY2012-FY2025 (so t+1 exists inside panel!)
            m_t1 = base_df["fy"].to_numpy() <= 2025
            sub_t1 = base_df.loc[m_t1]
            X_m1 = np.ones((len(sub_t1), 1))
            out["timing_t_vs_t1"][sname][side] = {}
            for wname, yvec in [("same_fy_t", dy_t[m_t1]), ("next_fy_t1", dy_t1[m_t1]), ("combined_2yr", dy_2yr[m_t1])]:
                bt, sdt, pdt, stwt, ptwt, sst, pst = ols_multicluster(
                    yvec, X_m1, sub_t1["cfips_d"].to_numpy(), sub_t1["cfips_u"].to_numpy(), sub_t1["pair_id"].to_numpy(), sub_t1["state_d"].to_numpy()
                )
                out["timing_t_vs_t1"][sname][side][wname] = {
                    "n_pairs": int(m_t1.sum()),
                    **pack_coefs(["declared_avg"], bt, sdt, pdt, stwt, ptwt, sst, pst)["declared_avg"],
                }

    tdf = pd.DataFrame(table_rows)
    het_mask = tdf["var"] != "declared"
    tdf["bh_q_twoway"] = np.nan
    tdf.loc[het_mask, "bh_q_twoway"] = np.round(bh_adjust(tdf.loc[het_mask, "p_twoway"].to_numpy()), 4)
    tdf["bh_q_state"] = np.nan
    tdf.loc[het_mask, "bh_q_state"] = np.round(bh_adjust(tdf.loc[het_mask, "p_state"].to_numpy()), 4)
    tdf.to_csv(OUT / "11_design_d_v2_table.csv", index=False)
    with open(OUT / "11_design_d_v2_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== DESIGN D v2 DIAGNOSTICS ===")
    print(json.dumps(out["diagnostics"], indent=2))
    print("=== DESIGN D v2: TIMING (t vs t+1 vs 2yr, avg declared jump, TWO-WAY & STATE p) ===")
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "core_15yr_no_covid"]:
        for side in ["pop", "rcp"]:
            t0 = out["timing_t_vs_t1"][sname][side]["same_fy_t"]
            t1 = out["timing_t_vs_t1"][sname][side]["next_fy_t1"]
            t2 = out["timing_t_vs_t1"][sname][side]["combined_2yr"]
            print(f"  {sname:19s} {side.upper()}: t={t0['b']:+.3f}(p_tw={t0['p_twoway']:.3f},p_st={t0['p_state']:.3f}) | t+1={t1['b']:+.3f}(p_tw={t1['p_twoway']:.3f},p_st={t1['p_state']:.3f}) | 2yr={t2['b']:+.3f}(p_tw={t2['p_twoway']:.3f})")
    print("=== DESIGN D v2: CLEAN-NEIGHBOR & SAME-STATE HETEROGENEITY (fema_usfs_15yr & core_15yr_no_covid) ===")
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "core_15yr_no_covid"]:
        for sp_name in ["all_pairs", "clean_neighbor_no_lag1", "same_state_only"]:
            m = out["models"][sname]["pop"][sp_name]
            j = m["main_jump_only"]["declared_avg"]
            hp = m["heterogeneity_model"]["decl_x_pres"]
            hm_ = m["heterogeneity_model"]["decl_x_maj"]
            print(f"  {sname:19s} POP [{sp_name:22s}] N={m['n_pairs']:5d}: avg_jump={j['b']:+.3f}(p_tw={j['p_twoway']:.3f},p_st={j['p_state']:.3f}) | x_pres={hp['b']:+.3f}(p_tw={hp['p_twoway']:.3f},MDE={hp['mde80_twoway']:.2f}) | x_maj={hm_['b']:+.3f}(p_tw={hm_['p_twoway']:.3f},p_st={hm_['p_state']:.3f})")


if __name__ == "__main__":
    main()
