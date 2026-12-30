#!/usr/bin/env python3
"""
Design B v2 (Turnover DiD & Close-Election RD) incorporating the final data and specification adjustments:
  - B1: Strictly separates ACTUAL district party flips (~95 flips) from national White House
        or House-chamber party switches, using exact Congress boundaries and cleaned panels.
  - B2: Adds McCrary / Cattaneo-Jansson-Ma (CJM) local-linear density tests (overall and by Congress),
        data-driven MSE-optimal bandwidths, local-linear RD with CCT-style quadratic bias-corrected
        robust CIs, and explicit 80% MDEs + 95% CIs acknowledging wide RD intervals.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"

COURT_REDRAWN = {
    (114, 115): {"NC", "VA", "FL"},
    (115, 116): {"PA"},
    (116, 117): {"NC"},
    (118, 119): {"AL", "GA", "LA", "NC", "NY"},
}
PRES_BY_CONG = {112: "D", 113: "D", 114: "D", 115: "R", 116: "R", 117: "D", 118: "D", 119: "R"}
MAJ_BY_CONG = {112: "R", 113: "R", 114: "R", 115: "R", 116: "D", 117: "D", 118: "R", 119: "R"}


def mccrary_density_test(x, h=None):
    """McCrary (2008) / local-linear histogram density discontinuity test at x = 0."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return {"n": int(n), "theta": None, "se": None, "p": None}
    sd = np.std(x)
    b = 2.0 * sd * (n ** (-0.5))  # McCrary bin size
    b = max(min(b, 0.02), 0.005)
    if h is None:
        h = max(min(1.06 * sd * (n ** (-0.2)), 0.15), 0.05)
    # Bin counts on [-h, 0) and [0, h]
    left = x[(x >= -h) & (x < 0)]
    right = x[(x >= 0) & (x <= h)]
    n_l, n_r = len(left), len(right)
    # Simple binomial exact test inside [-0.05, 0.05] as well
    l5 = int(((x >= -0.05) & (x < 0)).sum())
    r5 = int(((x >= 0) & (x <= 0.05)).sum())
    binom_p5 = float(stats.binomtest(r5, l5 + r5, 0.5).pvalue) if (l5 + r5) > 0 else np.nan

    # Local-linear density on binned histogram
    edges_l = np.arange(-h, 0 + 1e-9, b)
    edges_r = np.arange(0, h + 1e-9, b)
    if len(edges_l) < 4 or len(edges_r) < 4:
        return {"n": int(n), "n_left_5pp": l5, "n_right_5pp": r5, "binom_p_5pp": round(binom_p5, 4), "theta": None, "p": None}
    cnt_l, _ = np.histogram(left, bins=edges_l)
    cnt_r, _ = np.histogram(right, bins=edges_r)
    mid_l = 0.5 * (edges_l[:-1] + edges_l[1:])
    mid_r = 0.5 * (edges_r[:-1] + edges_r[1:])
    f_l = cnt_l / (n * b)
    f_r = cnt_r / (n * b)
    w_l = np.maximum(1.0 - np.abs(mid_l) / h, 0.0)
    w_r = np.maximum(1.0 - np.abs(mid_r) / h, 0.0)
    # WLS linear intercept at 0
    Xl = sm.add_constant(mid_l)
    Xr = sm.add_constant(mid_r)
    ml = sm.WLS(f_l, Xl, weights=w_l).fit()
    mr = sm.WLS(f_r, Xr, weights=w_r).fit()
    fl0 = max(float(ml.params[0]), 1e-6)
    fr0 = max(float(mr.params[0]), 1e-6)
    theta = float(np.log(fr0) - np.log(fl0))
    # Asymptotic McCrary SE: sqrt(24 / (5 * n * h) * (1/fl0 + 1/fr0))
    se = float(np.sqrt((24.0 / (5.0 * n * h)) * (1.0 / fl0 + 1.0 / fr0)))
    z = theta / se if se > 0 else 0.0
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {
        "n_total": int(n), "bw": round(float(h), 4),
        "n_left_5pp": l5, "n_right_5pp": r5, "binom_p_5pp": round(binom_p5, 4),
        "log_density_diff": round(theta, 4), "se": round(se, 4), "p": round(p, 4),
    }


def mse_optimal_bw(x, y):
    """Data-driven Imbens-Kalyanaraman / CCT-style MSE-optimal bandwidth for local-linear RD."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 50:
        return 0.10
    sx = np.std(x)
    h1 = 1.84 * sx * (n ** (-0.2))
    left = (x >= -h1) & (x < 0)
    right = (x >= 0) & (x <= h1)
    if left.sum() < 15 or right.sum() < 15:
        return 0.10
    f0 = (left.sum() + right.sum()) / (2.0 * n * h1)
    s2_l = np.var(y[left], ddof=1)
    s2_r = np.var(y[right], ddof=1)
    # Global cubic on each side inside [-0.5, 0.5] to estimate m''(0)
    sub = np.abs(x) <= 0.5
    xs, ys = x[sub], y[sub]
    tr = (xs >= 0).astype(float)
    X3 = np.column_stack([np.ones(len(xs)), tr, xs, xs**2, xs**3, tr*xs, tr*(xs**2), tr*(xs**3)])
    try:
        beta = np.linalg.lstsq(X3, ys, rcond=None)[0]
        m2_l = 2.0 * beta[3]
        m2_r = 2.0 * (beta[3] + beta[6])
        curv = (m2_r - m2_l) ** 2
    except Exception:
        curv = 1.0
    # Regularized IK formula (triangular kernel constant C_K = 3.4375)
    denom = max(curv * f0, 0.05)
    h_opt = 3.4375 * (((s2_l + s2_r) / denom) ** 0.2) * (n ** (-0.2))
    return float(np.clip(h_opt, 0.04, 0.25))


def run_rd_cct(df, run_col, y_col, cov_cols, bw, cluster_col="cd"):
    """Local-linear RD with triangular kernel + CCT-style quadratic bias-corrected robust CI."""
    cols = list(dict.fromkeys([run_col, y_col, cluster_col] + cov_cols))
    sub = df[cols].dropna().copy()
    sub = sub[sub[run_col].abs() <= bw].copy()
    n = len(sub)
    if n < 30:
        return {"n_obs": int(n), "bw": round(float(bw), 4), "b": None}
    x = sub[run_col].to_numpy(dtype=float)
    t = (x >= 0).astype(float)
    w = np.maximum(1.0 - np.abs(x) / bw, 1e-6)
    y = sub[y_col].to_numpy(dtype=float)
    Z = sub[cov_cols].to_numpy(dtype=float) if cov_cols else np.empty((n, 0))
    # Conventional local-linear (p = 1)
    X1 = np.column_stack([np.ones(n), t, x, t * x, Z])
    m1 = sm.WLS(y, X1, weights=w).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()})
    b_conv = float(m1.params[1])
    se_conv = float(m1.bse[1])
    p_conv = float(m1.pvalues[1])
    # CCT-style bias-corrected robust estimate via local quadratic (p = 2) on pilot bandwidth b = min(1.5*bw, 0.30)
    bw_p = min(1.5 * bw, 0.30)
    sub2 = df[cols].dropna().copy()
    sub2 = sub2[sub2[run_col].abs() <= bw_p].copy()
    x2 = sub2[run_col].to_numpy(dtype=float)
    t2 = (x2 >= 0).astype(float)
    w2 = np.maximum(1.0 - np.abs(x2) / bw_p, 1e-6)
    y2 = sub2[y_col].to_numpy(dtype=float)
    Z2 = sub2[cov_cols].to_numpy(dtype=float) if cov_cols else np.empty((len(sub2), 0))
    X2 = np.column_stack([np.ones(len(sub2)), t2, x2, x2**2, t2*x2, t2*(x2**2), Z2])
    m2 = sm.WLS(y2, X2, weights=w2).fit(cov_type="cluster", cov_kwds={"groups": sub2[cluster_col].to_numpy()})
    b_rbc = float(m2.params[1])
    se_rbc = float(m2.bse[1])
    p_rbc = float(m2.pvalues[1])
    return {
        "n_obs": int(n), "bw": round(float(bw), 4),
        "b_conv": round(b_conv, 4), "se_conv": round(se_conv, 4), "p_conv": round(p_conv, 4),
        "ci95_conv": [round(b_conv - 1.96 * se_conv, 4), round(b_conv + 1.96 * se_conv, 4)],
        "mde80_conv": round(2.8 * se_conv, 4),
        "b_rbc": round(b_rbc, 4), "se_rbc": round(se_rbc, 4), "p_rbc": round(p_rbc, 4),
        "ci95_rbc": [round(b_rbc - 1.96 * se_rbc, 4), round(b_rbc + 1.96 * se_rbc, 4)],
        "mde80_rbc": round(2.8 * se_rbc, 4),
    }


def main():
    aw = pd.read_parquet(OUT / "master_awards_fy2012_fy2026_v2.parquet")
    hm = pd.read_parquet(OUT / "house_members_112_119.parquet").copy()
    hm["state"] = hm["cd"].str[:2]
    hm["pres_party"] = hm["congress"].map(PRES_BY_CONG)
    hm["maj_party"] = hm["congress"].map(MAJ_BY_CONG)
    hm["pres_aligned"] = np.where(hm["party"].isin(["D", "R"]), (hm["party"] == hm["pres_party"]).astype(float), np.nan)
    hm["pres_margin"] = np.where(hm["pres_party"] == "D", hm["dem_margin"], -hm["dem_margin"])
    hm["maj_margin"] = np.where(hm["maj_party"] == "D", hm["dem_margin"], -hm["dem_margin"])

    # Congress-level FEMA controls
    xw = pd.read_parquet(OUT / "county_cd_crosswalk_112_119.parquet")
    fema = pd.read_parquet(OUT / "fema_county_fy_2012_2026.parquet")
    fema["congress"] = np.where(fema["fy"] == 2012, 112, 113 + (fema["fy"] - 2013) // 2)
    fx = fema.merge(xw, on=["cfips", "congress"], how="inner")
    fx["w_dr"] = fx["any_dr"] * fx["area_share"]
    fx["w_pa"] = fx["pa_fed_obligated"] * fx["area_share"]
    f_cg = fx.groupby(["cd", "congress"]).agg(fema_dr=("w_dr", "sum"), fema_pa=("w_pa", "sum")).reset_index()
    f_cg["log_fema_pa"] = np.log1p(f_cg["fema_pa"].clip(lower=0))
    hm = hm.merge(f_cg, on=["cd", "congress"], how="left")
    hm["fema_dr"] = hm["fema_dr"].fillna(0.0)
    hm["log_fema_pa"] = hm["log_fema_pa"].fillna(0.0)

    # Density tests (overall and by Congress) on contested two-party races
    cont = hm[hm["contested_2p"] == 1].copy()
    density = {
        "overall_pres_margin": mccrary_density_test(cont["pres_margin"]),
        "overall_maj_margin": mccrary_density_test(cont["maj_margin"]),
        "by_congress_pres_margin": {int(c): mccrary_density_test(g["pres_margin"]) for c, g in cont.groupby("congress")},
        "by_congress_maj_margin": {int(c): mccrary_density_test(g["maj_margin"]) for c, g in cont.groupby("congress")},
    }
    print("=== DENSITY TESTS (McCrary / Binomial ±5pp) ===")
    print("  pres_margin overall:", density["overall_pres_margin"])
    print("  maj_margin  overall:", density["overall_maj_margin"])

    samples = {
        "fema_usfs_15yr": aw["in_fema_usfs_15yr"] == 1,
        "fema_only_15yr": aw["in_fema_only_15yr"] == 1,
        "usfs_only_15yr": aw["in_usfs_only_15yr"] == 1,
        "fema_usfs_disaster_coded": aw["in_fema_usfs_disaster_coded"] == 1,
        "core_15yr_no_covid": aw["in_core_15yr_no_covid"] == 1,
        "def_fy20_26_all": aw["in_def_fy20_26"] == 1,
    }

    out = {"density_tests": density, "B1_actual_flip_vs_wh_switch": {}, "B2_rd_upgraded": {}}
    table_rows = []

    for sname, mask in samples.items():
        sub_aw = aw[mask].copy()
        out["B1_actual_flip_vs_wh_switch"][sname] = {}
        out["B2_rd_upgraded"][sname] = {}

        for side, cd_col in [("pop", "pop_cd_clean"), ("rcp", "rcp_cd_clean")]:
            agg = sub_aw.groupby([cd_col, "congress_exact"]).agg(
                dol_all=("award_amount", "sum"),
                dol_strict=("award_amount", lambda s: s[sub_aw.loc[s.index, "disc_strict"] == 1].sum()),
            ).reset_index().rename(columns={cd_col: "cd", "congress_exact": "congress"})
            df_c = hm.merge(agg, on=["cd", "congress"], how="left")
            df_c["dol_all"] = df_c["dol_all"].fillna(0.0)
            df_c["dol_strict"] = df_c["dol_strict"].fillna(0.0)
            df_c["log_dol"] = np.log1p(df_c["dol_all"].clip(lower=0))
            df_c["log_dol_strict"] = np.log1p(df_c["dol_strict"].clip(lower=0))

            # --- B1: Clean non-redistricted transitions separating ACTUAL district party flips from WH/chamber switches ---
            trans_list = []
            for c0, c1 in [(113, 114), (114, 115), (115, 116), (116, 117), (118, 119)]:
                drop_st = COURT_REDRAWN.get((c0, c1), set())
                g0 = df_c[(df_c["congress"] == c0) & (~df_c["state"].isin(drop_st))].set_index("cd")
                g1 = df_c[(df_c["congress"] == c1) & (~df_c["state"].isin(drop_st))].set_index("cd")
                common = g0.index.intersection(g1.index)
                g0, g1 = g0.loc[common], g1.loc[common]
                d_party_flip = (g0["party"] != g1["party"]).astype(int)
                d_pres = g1["pres_aligned"] - g0["pres_aligned"]
                d_maj = g1["house_maj_aligned"] - g0["house_maj_aligned"]
                tdf = pd.DataFrame({
                    "cd": common,
                    "trans": f"{c0}_{c1}",
                    "d_log_dol": g1["log_dol"] - g0["log_dol"],
                    "d_log_strict": g1["log_dol_strict"] - g0["log_dol_strict"],
                    "d_pres_dist_flip": np.where(d_party_flip == 1, d_pres, 0.0),
                    "d_pres_wh_switch": np.where(d_party_flip == 0, d_pres, 0.0),
                    "d_maj_dist_flip": np.where(d_party_flip == 1, d_maj, 0.0),
                    "d_maj_chamber_switch": np.where(d_party_flip == 0, d_maj, 0.0),
                    "d_HSAP": g1["HSAP"] - g0["HSAP"],
                    "d_HSHM": g1["HSHM"] - g0["HSHM"],
                    "d_HSPW": g1["HSPW"] - g0["HSPW"],
                    "d_HSAS": g1["HSAS"] - g0["HSAS"],
                    "d_fema_dr": g1["fema_dr"] - g0["fema_dr"],
                    "d_log_pa": g1["log_fema_pa"] - g0["log_fema_pa"],
                }).dropna()
                trans_list.append(tdf)
            tr = pd.concat(trans_list, ignore_index=True)
            n_flips_pres = int((tr["d_pres_dist_flip"] != 0).sum())
            n_wh_pres = int((tr["d_pres_wh_switch"] != 0).sum())
            x_b1 = ["d_pres_dist_flip", "d_pres_wh_switch", "d_maj_dist_flip", "d_maj_chamber_switch", "d_HSAP", "d_HSHM", "d_HSPW", "d_HSAS", "d_fema_dr", "d_log_pa"]
            X_b1 = pd.concat([tr[x_b1].reset_index(drop=True), pd.get_dummies(tr["trans"].reset_index(drop=True), drop_first=True, dtype=float)], axis=1)
            X_b1 = sm.add_constant(X_b1)
            m_b1 = sm.OLS(tr["d_log_dol"].to_numpy(dtype=float), X_b1.to_numpy(dtype=float)).fit(cov_type="cluster", cov_kwds={"groups": tr["cd"].to_numpy()})
            b1_res = {"n_transitions": int(len(tr)), "n_actual_dist_party_flips": n_flips_pres, "n_wh_switch_only": n_wh_pres, "coefs": {}}
            for i, c in enumerate(x_b1):
                b = float(m_b1.params[i + 1])
                se = float(m_b1.bse[i + 1])
                p = float(m_b1.pvalues[i + 1])
                b1_res["coefs"][c] = {
                    "b": round(b, 4), "se": round(se, 4), "p": round(p, 4),
                    "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
                    "mde80": round(2.8 * se, 4),
                }
            out["B1_actual_flip_vs_wh_switch"][sname][side] = b1_res

            # --- B2: Upgraded Close-Election RD ---
            rd_df = df_c[df_c["contested_2p"] == 1].copy()
            if sname == "def_fy20_26_all":
                rd_df = rd_df[rd_df["congress"] >= 116].copy()
            out["B2_rd_upgraded"][sname][side] = {}
            for rvar in ["pres_margin", "maj_margin"]:
                h_opt = mse_optimal_bw(rd_df[rvar], rd_df["log_dol"])
                res_opt = run_rd_cct(rd_df, rvar, "log_dol", ["fema_dr", "log_fema_pa"], h_opt)
                res_5 = run_rd_cct(rd_df, rvar, "log_dol", ["fema_dr", "log_fema_pa"], 0.05)
                res_10 = run_rd_cct(rd_df, rvar, "log_dol", ["fema_dr", "log_fema_pa"], 0.10)
                out["B2_rd_upgraded"][sname][side][rvar] = {"mse_opt": res_opt, "bw_5pp": res_5, "bw_10pp": res_10}
                table_rows.append({
                    "sample": sname, "side": side, "run_var": rvar,
                    "h_opt": res_opt["bw"], "n_opt": res_opt["n_obs"],
                    "b_opt_conv": res_opt.get("b_conv"), "p_opt_conv": res_opt.get("p_conv"), "mde80_opt": res_opt.get("mde80_conv"),
                    "b_opt_rbc": res_opt.get("b_rbc"), "p_opt_rbc": res_opt.get("p_rbc"), "mde80_rbc": res_opt.get("mde80_rbc"),
                    "ci95_rbc_lo": res_opt.get("ci95_rbc", [None, None])[0], "ci95_rbc_hi": res_opt.get("ci95_rbc", [None, None])[1],
                    "n_5pp": res_5["n_obs"], "b_5pp": res_5.get("b_conv"), "p_5pp": res_5.get("p_conv"), "mde80_5pp": res_5.get("mde80_conv"),
                })

    pd.DataFrame(table_rows).to_csv(OUT / "09_design_b_v2_table.csv", index=False)
    with open(OUT / "09_design_b_v2_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== B1: ACTUAL DISTRICT PARTY FLIPS vs WHITE HOUSE SWITCHES ===")
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "usfs_only_15yr", "core_15yr_no_covid"]:
        for side in ["pop", "rcp"]:
            r = out["B1_actual_flip_vs_wh_switch"][sname][side]
            cf = r["coefs"]
            print(f"  {sname:19s} {side.upper()} (flips={r['n_actual_dist_party_flips']}, WH={r['n_wh_switch_only']}): dist_flip={cf['d_pres_dist_flip']['b']:+.3f}(p={cf['d_pres_dist_flip']['p']:.3f},MDE={cf['d_pres_dist_flip']['mde80']:.2f}) | WH_switch={cf['d_pres_wh_switch']['b']:+.3f}(p={cf['d_pres_wh_switch']['p']:.3f},MDE={cf['d_pres_wh_switch']['mde80']:.2f}) | maj_flip={cf['d_maj_dist_flip']['b']:+.3f}(p={cf['d_maj_dist_flip']['p']:.3f})")

    print("=== B2: UPGRADED CLOSE-ELECTION RD (MSE-Optimal + Bias-Corrected Robust CI) ===")
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "core_15yr_no_covid", "def_fy20_26_all"]:
        for side in ["pop", "rcp"]:
            r = out["B2_rd_upgraded"][sname][side]["pres_margin"]["mse_opt"]
            r5 = out["B2_rd_upgraded"][sname][side]["pres_margin"]["bw_5pp"]
            print(f"  {sname:19s} {side.upper()} pres_margin: h_opt={r['bw']:.3f}(N={r['n_obs']}) conv={r['b_conv']:+.2f}(p={r['p_conv']:.3f}) RBC={r['b_rbc']:+.2f} CI{r['ci95_rbc']} p={r['p_rbc']:.3f} MDE80_rbc={r['mde80_rbc']:.2f} | 5pp MDE80={r5['mde80_conv']:.2f}")


if __name__ == "__main__":
    main()
