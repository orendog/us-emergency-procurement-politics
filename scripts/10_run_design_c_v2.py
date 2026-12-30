#!/usr/bin/env python3
"""
Design C v2 (Competed vs. Discretionary Triple-Difference) incorporating the final data and specification adjustments:
  - Uses master_awards_fy2012_fy2026_v2.parquet (fixed '|' DEF parser, exact Congress/President date
    boundaries, fixed is_order_v2 including DO & BPA).
  - Clean panels: fema_usfs_15yr, fema_only_15yr, usfs_only_15yr, fema_usfs_disaster_coded,
    core_15yr_no_covid, def_fy20_26_all.
  - Reports 95% CIs, 80% MDEs, TOST equivalence bounds (±2 pp & ±5 pp in C1; ±0.25 & ±0.50 in C2),
    and Benjamini-Hochberg q-values.
  - Adds explicit Local-Area Set-Aside (48 CFR 26.202, 584 awards) legal-targeting test.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"


def tost_p(b, se, delta):
    if se <= 0 or not np.isfinite(se):
        return np.nan
    return float(max(1.0 - stats.norm.cdf((b + delta) / se), stats.norm.cdf((b - delta) / se)))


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


def run_award_fe(df, y_col, side, extra_controls=True):
    cd_col = f"{side}_cd_clean"
    pol = [f"{side}_pres_aligned", f"{side}_house_maj_aligned", f"{side}_HSAP", f"{side}_HSHM", f"{side}_HSPW", f"{side}_HSAS", f"{side}_HSSM"]
    fe_col = "cell_fe"
    cols = list(dict.fromkeys([y_col, cd_col, fe_col, "log_amt", "is_order_v2"] + pol))
    sub = df[cols].dropna().copy()
    if len(sub) < 100:
        return None
    # Drop singleton FE cells
    vc = sub[fe_col].value_counts()
    sub = sub[sub[fe_col].isin(vc[vc > 1].index)].copy()
    x_cols = pol + (["log_amt", "is_order_v2"] if extra_controls else ["log_amt"])
    # Within-cell demeaning
    M = sub[[y_col] + x_cols].to_numpy(dtype=float, copy=True)
    codes = sub[fe_col].astype("category").cat.codes.to_numpy()
    n_g = int(codes.max()) + 1
    cnt = np.bincount(codes, minlength=n_g).astype(float)
    for j in range(M.shape[1]):
        s = np.bincount(codes, weights=M[:, j], minlength=n_g)
        M[:, j] -= (s / np.maximum(cnt, 1.0))[codes]
    y = M[:, 0]
    X = M[:, 1:]
    keep = [i for i in range(X.shape[1]) if np.std(X[:, i]) > 1e-10]
    X_use = X[:, keep]
    names_use = [x_cols[i] for i in keep]
    mod = sm.OLS(y, X_use).fit(cov_type="cluster", cov_kwds={"groups": sub[cd_col].to_numpy()})
    res = {"n_obs": int(len(sub)), "y_mean": round(float(sub[y_col].mean()), 4), "coefs": {}}
    for i, c in enumerate(names_use):
        b = float(mod.params[i])
        se = float(mod.bse[i])
        p = float(mod.pvalues[i])
        res["coefs"][c] = {
            "b": round(b, 4), "se": round(se, 4), "p": round(p, 4),
            "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
            "mde80": round(2.8 * se, 4),
            "tost_p_2pp": round(tost_p(b, se, 0.02), 4),
            "tost_p_5pp": round(tost_p(b, se, 0.05), 4),
        }
    return res


def demean_twoway(M, ent, tim, n_iter=35):
    M = M.copy()
    n_e, n_t = int(ent.max()) + 1, int(tim.max()) + 1
    ce = np.bincount(ent, minlength=n_e).astype(float)
    ct = np.bincount(tim, minlength=n_t).astype(float)
    for _ in range(n_iter):
        for j in range(M.shape[1]):
            M[:, j] -= (np.bincount(ent, weights=M[:, j], minlength=n_e) / np.maximum(ce, 1.0))[ent]
            M[:, j] -= (np.bincount(tim, weights=M[:, j], minlength=n_t) / np.maximum(ct, 1.0))[tim]
    return M


def main():
    aw = pd.read_parquet(OUT / "master_awards_fy2012_fy2026_v2.parquet").copy()
    aw["log_amt"] = np.log1p(aw["award_amount"].clip(lower=0))
    aw["naics2"] = aw["naics_code"].fillna("00").astype(str).str[:2]
    aw["cell_fe"] = aw["awarding_sub_agency_name"].fillna("UNK").astype(str) + "_" + aw["fy"].astype(str) + "_" + aw["naics2"]

    samples = {
        "fema_usfs_15yr": aw["in_fema_usfs_15yr"] == 1,
        "fema_only_15yr": aw["in_fema_only_15yr"] == 1,
        "usfs_only_15yr": aw["in_usfs_only_15yr"] == 1,
        "fema_usfs_disaster_coded": aw["in_fema_usfs_disaster_coded"] == 1,
        "core_15yr_no_covid": aw["in_core_15yr_no_covid"] == 1,
        "def_fy20_26_all": aw["in_def_fy20_26"] == 1,
    }

    out = {"C1_award_level": {}, "C1_standalone_vs_order": {}, "C1b_local_area_set_aside": {}, "C2_stacked_ddd": {}}
    table_rows = []

    # C1 Award-level across all 3 discretion measures
    for sname, mask in samples.items():
        sub = aw[mask]
        out["C1_award_level"][sname] = {}
        for side in ["pop", "rcp"]:
            out["C1_award_level"][sname][side] = {}
            for dc in ["disc_strict", "disc_broad", "disc_single_offer"]:
                m = run_award_fe(sub, dc, side)
                out["C1_award_level"][sname][side][dc] = m
                if m:
                    for k in [f"{side}_pres_aligned", f"{side}_house_maj_aligned", f"{side}_HSAP", f"{side}_HSHM", f"{side}_HSPW", f"{side}_HSAS"]:
                        if k in m["coefs"]:
                            c = m["coefs"][k]
                            table_rows.append({
                                "part": "C1", "sample": sname, "side": side, "measure": dc,
                                "var": k.replace(f"{side}_", ""), "n_obs": m["n_obs"], "y_mean": m["y_mean"],
                                "b": c["b"], "se": c["se"], "p": c["p"],
                                "ci95_lo": c["ci95"][0], "ci95_hi": c["ci95"][1],
                                "mde80": c["mde80"], "tost_p_2pp": c["tost_p_2pp"], "tost_p_5pp": c["tost_p_5pp"],
                            })

    # C1 Standalone vs Parent-IDV Orders (using fixed is_order_v2!) on core_15yr_no_covid
    core = aw[aw["in_core_15yr_no_covid"] == 1]
    for grp, gmask in [("standalone", core["is_order_v2"] == 0), ("parent_idv_order", core["is_order_v2"] == 1)]:
        out["C1_standalone_vs_order"][grp] = {}
        for side in ["pop", "rcp"]:
            out["C1_standalone_vs_order"][grp][side] = {}
            for dc in ["disc_strict", "disc_broad", "disc_single_offer"]:
                out["C1_standalone_vs_order"][grp][side][dc] = run_award_fe(core[gmask], dc, side, extra_controls=False)

    # C1b Local-Area Set-Aside (48 CFR 26.202, 584 awards)
    for sname in ["fema_only_15yr", "core_15yr_no_covid"]:
        sub = aw[samples[sname]]
        out["C1b_local_area_set_aside"][sname] = {}
        for side in ["pop", "rcp"]:
            out["C1b_local_area_set_aside"][sname][side] = run_award_fe(sub, "local_area_set_aside", side)

    # C2 Stacked District x FY x Discretion DDD (absorbing District x FY FE via exact difference y_disc - y_comp)
    hm = pd.read_parquet(OUT / "house_members_112_119.parquet").copy()
    fy_rows = []
    for fy in range(2012, 2027):
        cong = 112 if fy == 2012 else 113 + (fy - 2013) // 2
        pp = "D" if (2012 <= fy <= 2016 or 2021 <= fy <= 2024) else "R"
        sub_h = hm[hm["congress"] == cong].copy()
        sub_h["fy"] = fy
        sub_h["pres_aligned_fy"] = np.where(sub_h["party"].isin(["D", "R"]), (sub_h["party"] == pp).astype(float), 0.0)
        fy_rows.append(sub_h)
    panel = pd.concat(fy_rows, ignore_index=True)
    panel["state"] = panel["cd"].str[:2]
    panel["era"] = np.where(panel["congress"] == 112, "112", np.where(panel["congress"] <= 117, "113_117", "118_119"))
    panel["cd_era"] = panel["cd"] + "_" + panel["era"]

    x_c2 = ["pres_aligned_fy", "house_maj_aligned", "HSAP", "HSHM", "HSPW", "HSAS"]
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "core_15yr_no_covid", "def_fy20_26_all"]:
        sub = aw[samples[sname]]
        y0 = 2020 if sname == "def_fy20_26_all" else 2012
        out["C2_stacked_ddd"][sname] = {}
        for side, cd_col in [("pop", "pop_cd_clean"), ("rcp", "rcp_cd_clean")]:
            out["C2_stacked_ddd"][sname][side] = {}
            for dc in ["disc_strict", "disc_broad", "disc_single_offer"]:
                s_valid = sub[sub[dc].notna()]
                g_d = s_valid[s_valid[dc] == 1].groupby([cd_col, "fy"])["award_amount"].sum().reset_index(name="dol_disc").rename(columns={cd_col: "cd"})
                g_c = s_valid[s_valid[dc] == 0].groupby([cd_col, "fy"])["award_amount"].sum().reset_index(name="dol_comp").rename(columns={cd_col: "cd"})
                df_p = panel[panel["fy"] >= y0].merge(g_d, on=["cd", "fy"], how="left").merge(g_c, on=["cd", "fy"], how="left")
                df_p["dol_disc"] = df_p["dol_disc"].fillna(0.0)
                df_p["dol_comp"] = df_p["dol_comp"].fillna(0.0)
                df_p["diff_log"] = np.log1p(df_p["dol_disc"]) - np.log1p(df_p["dol_comp"])
                vc = df_p["cd_era"].value_counts()
                df_p = df_p[df_p["cd_era"].isin(vc[vc > 1].index)].copy()
                M = df_p[["diff_log"] + x_c2].to_numpy(dtype=float, copy=True)
                ent = df_p["cd_era"].astype("category").cat.codes.to_numpy()
                tim = df_p["fy"].astype("category").cat.codes.to_numpy()
                Md = demean_twoway(M, ent, tim)
                mod = sm.OLS(Md[:, 0], Md[:, 1:]).fit(cov_type="cluster", cov_kwds={"groups": df_p["cd_era"].to_numpy()})
                res = {"n_obs": int(len(df_p)), "coefs": {}}
                for i, c in enumerate(x_c2):
                    b, se, p = float(mod.params[i]), float(mod.bse[i]), float(mod.pvalues[i])
                    res["coefs"][c] = {
                        "b": round(b, 4), "se": round(se, 4), "p": round(p, 4),
                        "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
                        "mde80": round(2.8 * se, 4),
                        "tost_p_25": round(tost_p(b, se, 0.25), 4),
                        "tost_p_50": round(tost_p(b, se, 0.50), 4),
                    }
                out["C2_stacked_ddd"][sname][side][dc] = res

    tdf = pd.DataFrame(table_rows)
    tdf["bh_q"] = np.round(bh_adjust(tdf["p"].to_numpy()), 4)
    tdf.to_csv(OUT / "10_design_c_v2_table.csv", index=False)
    with open(OUT / "10_design_c_v2_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== DESIGN C1 HEADLINE (pres_aligned, Agency x FY x NAICS2 FE) ===")
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "usfs_only_15yr", "core_15yr_no_covid", "def_fy20_26_all"]:
        for side in ["pop", "rcp"]:
            m = out["C1_award_level"][sname][side]["disc_strict"]
            c = m["coefs"][f"{side}_pres_aligned"]
            mb = out["C1_award_level"][sname][side]["disc_broad"]
            cb = mb["coefs"][f"{side}_pres_aligned"]
            print(f"  {sname:20s} {side.upper()} strict(N={m['n_obs']:5d}): b={c['b']:+.4f} p={c['p']:.3f} MDE={c['mde80']:.3f} TOST2pp={c['tost_p_2pp']:.3f} | broad: b={cb['b']:+.4f} p={cb['p']:.3f} MDE={cb['mde80']:.3f}")

    print("=== DESIGN C1b: LOCAL-AREA SET-ASIDE (48 CFR 26.202) ===")
    for sname in ["fema_only_15yr", "core_15yr_no_covid"]:
        for side in ["pop", "rcp"]:
            m = out["C1b_local_area_set_aside"][sname][side]
            c = m["coefs"][f"{side}_pres_aligned"]
            cm = m["coefs"][f"{side}_house_maj_aligned"]
            print(f"  {sname:20s} {side.upper()} (N={m['n_obs']:5d}, mean={m['y_mean']:.4f}): pres={c['b']:+.4f}(p={c['p']:.3f},MDE={c['mde80']:.3f}) | maj={cm['b']:+.4f}(p={cm['p']:.3f})")

    print("=== DESIGN C2: STACKED DDD (pres_aligned_fy) ===")
    for sname in ["fema_usfs_15yr", "fema_only_15yr", "core_15yr_no_covid"]:
        for side in ["pop", "rcp"]:
            cs = out["C2_stacked_ddd"][sname][side]["disc_strict"]["coefs"]["pres_aligned_fy"]
            cb = out["C2_stacked_ddd"][sname][side]["disc_broad"]["coefs"]["pres_aligned_fy"]
            co = out["C2_stacked_ddd"][sname][side]["disc_single_offer"]["coefs"]["pres_aligned_fy"]
            print(f"  {sname:20s} {side.upper()}: strict={cs['b']:+.3f}(p={cs['p']:.3f},MDE={cs['mde80']:.2f}) | broad={cb['b']:+.3f}(p={cb['p']:.3f},MDE={cb['mde80']:.2f}) | 1-offer={co['b']:+.3f}(p={co['p']:.3f},MDE={co['mde80']:.2f})")


if __name__ == "__main__":
    main()
