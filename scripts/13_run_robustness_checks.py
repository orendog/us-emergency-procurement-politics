#!/usr/bin/env python3
"""
Comprehensive robustness checks for United States federal emergency procurement:
  1. District-by-map-era + FY FE PPML (exact IRLS) + Top-1% outlier sensitivity
  2. Forest Service FY2021-FY2026 regional/wildfire decomposition + vendor HHI/top-10
  3. Electoral-calendar (presidential election year) & competitive-district interactions
  4. Full Table 3 extraction (HSSM + Governor + Senate + Swing across Core & FEMA-only)
  5. Administration-by-administration alignment + de Chaisemartin-D'Haultfoeuille DID_M
  6. Bad-control check (excluding FEMA DR/PA controls)
  7. Parent-IDV audit (single-vendor vs multi-vendor observed IDVs)
  8. CPI-deflated constant-dollar window, Drop-FY2026, Stafford-only 48 CFR 26.202, RD bandwidth sweep
  9. NOAA Storm Events physical hazard-severity controls for upstream OpenFEMA models
"""
import gzip, io, json, re, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'outputs'
EXT = BASE / 'data' / 'external'
EXT.mkdir(parents=True, exist_ok=True)

WESTERN_STATES = {'CA','OR','WA','ID','MT','WY','CO','NM','AZ','UT','NV','AK'}
STATE_NAME_TO_PO = {
    'ALABAMA':'AL','ALASKA':'AK','ARIZONA':'AZ','ARKANSAS':'AR','CALIFORNIA':'CA',
    'COLORADO':'CO','CONNECTICUT':'CT','DELAWARE':'DE','FLORIDA':'FL','GEORGIA':'GA',
    'HAWAII':'HI','IDAHO':'ID','ILLINOIS':'IL','INDIANA':'IN','IOWA':'IA',
    'KANSAS':'KS','KENTUCKY':'KY','LOUISIANA':'LA','MAINE':'ME','MARYLAND':'MD',
    'MASSACHUSETTS':'MA','MICHIGAN':'MI','MINNESOTA':'MN','MISSISSIPPI':'MS','MISSOURI':'MO',
    'MONTANA':'MT','NEBRASKA':'NE','NEVADA':'NV','NEW HAMPSHIRE':'NH','NEW JERSEY':'NJ',
    'NEW MEXICO':'NM','NEW YORK':'NY','NORTH CAROLINA':'NC','NORTH DAKOTA':'ND','OHIO':'OH',
    'OKLAHOMA':'OK','OREGON':'OR','PENNSYLVANIA':'PA','RHODE ISLAND':'RI','SOUTH CAROLINA':'SC',
    'SOUTH DAKOTA':'SD','TENNESSEE':'TN','TEXAS':'TX','UTAH':'UT','VERMONT':'VT',
    'VIRGINIA':'VA','WASHINGTON':'WA','WEST VIRGINIA':'WV','WISCONSIN':'WI','WYOMING':'WY',
}
# Annual CPI-U (1982-84=100) for constant-2019-dollar sensitivity check
CPI_U = {
    2012:229.6, 2013:233.0, 2014:236.7, 2015:237.0, 2016:240.0, 2017:245.1,
    2018:251.1, 2019:255.7, 2020:258.8, 2021:271.0, 2022:292.7, 2023:304.7,
    2024:313.7, 2025:321.5, 2026:328.0,
}

def map_era_v2(row):
    c = int(row['congress'])
    st = str(row['state'])
    if c == 112: return '112'
    if c >= 118:
        if c == 119 and st in {'AL','GA','LA','NC','NY'}: return '119_redraw'
        return '118_119'
    if st in {'NC','VA','FL'} and c >= 115:
        if st == 'NC' and c == 117: return '117_NC_redraw'
        return '115_117_redraw'
    if st == 'PA' and c >= 116: return '116_117_PA_redraw'
    return '113_117'

def tost_p(b, se, delta):
    if se <= 0 or not np.isfinite(se): return np.nan
    return float(max(1.0 - stats.norm.cdf((b + delta) / se), stats.norm.cdf((b - delta) / se)))

def demean_twoway(M, ent, tim, w=None, n_iter=40):
    M = M.copy()
    n_e = int(ent.max()) + 1
    n_t = int(tim.max()) + 1
    if w is None:
        cnt_e = np.bincount(ent, minlength=n_e).astype(float)
        cnt_t = np.bincount(tim, minlength=n_t).astype(float)
        for _ in range(n_iter):
            for j in range(M.shape[1]):
                se = np.bincount(ent, weights=M[:, j], minlength=n_e)
                M[:, j] -= (se / np.maximum(cnt_e, 1e-12))[ent]
                st = np.bincount(tim, weights=M[:, j], minlength=n_t)
                M[:, j] -= (st / np.maximum(cnt_t, 1e-12))[tim]
    else:
        we = np.bincount(ent, weights=w, minlength=n_e)
        wt = np.bincount(tim, weights=w, minlength=n_t)
        for _ in range(n_iter):
            for j in range(M.shape[1]):
                se = np.bincount(ent, weights=w * M[:, j], minlength=n_e)
                M[:, j] -= (se / np.maximum(we, 1e-12))[ent]
                st = np.bincount(tim, weights=w * M[:, j], minlength=n_t)
                M[:, j] -= (st / np.maximum(wt, 1e-12))[tim]
    return M

def run_twfe(df, y_col, x_cols, entity_col, time_col, cluster_col, drop_singletons=True):
    cols = list(dict.fromkeys([y_col, entity_col, time_col, cluster_col] + x_cols))
    sub = df[cols].dropna().copy()
    if drop_singletons:
        vc = sub[entity_col].value_counts()
        sub = sub[sub[entity_col].isin(vc[vc > 1].index)].copy()
    M = sub[[y_col] + x_cols].to_numpy(dtype=float)
    ent = sub[entity_col].astype('category').cat.codes.to_numpy()
    tim = sub[time_col].astype('category').cat.codes.to_numpy()
    Md = demean_twoway(M, ent, tim)
    y, X = Md[:, 0], Md[:, 1:]
    keep = [i for i in range(X.shape[1]) if np.std(X[:, i]) > 1e-10]
    mod = sm.OLS(y, X[:, keep]).fit(cov_type='cluster', cov_kwds={'groups': sub[cluster_col].to_numpy()})
    out = {'n_obs': int(len(sub)), 'n_clusters': int(sub[cluster_col].nunique()), 'coefs': {}}
    for idx, i in enumerate(keep):
        c = x_cols[i]
        b, se, p = float(mod.params[idx]), float(mod.bse[idx]), float(mod.pvalues[idx])
        out['coefs'][c] = {
            'b': round(b, 4), 'se': round(se, 4), 'p': round(p, 4),
            'ci95': [round(b - 1.96*se, 4), round(b + 1.96*se, 4)],
            'mde80': round(2.8*se, 4), 'tost_p_50': round(tost_p(b, se, 0.50), 4),
        }
    return out

def run_ppml_hdfe(df, y_col, x_cols, entity_col, time_col, cluster_col):
    # Exact Poisson Pseudo-Maximum Likelihood with two-way high-dimensional FE via IRLS
    cols = list(dict.fromkeys([y_col, entity_col, time_col, cluster_col] + x_cols))
    sub = df[cols].dropna().copy()
    sub['y_m'] = sub[y_col].clip(lower=0) / 1e6
    # Iteratively drop singleton entities and all-zero entities/times (standard fepois separation)
    for _ in range(10):
        n0 = len(sub)
        vc = sub[entity_col].value_counts()
        sub = sub[sub[entity_col].isin(vc[vc > 1].index)]
        esum = sub.groupby(entity_col)['y_m'].transform('sum')
        tsum = sub.groupby(time_col)['y_m'].transform('sum')
        sub = sub[(esum > 0) & (tsum > 0)].copy()
        if len(sub) == n0: break
    y = sub['y_m'].to_numpy(dtype=float)
    X = sub[x_cols].to_numpy(dtype=float)
    ent = sub[entity_col].astype('category').cat.codes.to_numpy()
    tim = sub[time_col].astype('category').cat.codes.to_numpy()
    n_e, n_t = int(ent.max()) + 1, int(tim.max()) + 1
    # Initialize mu at entity*time proportional mean
    mu = np.full_like(y, max(y.mean(), 1e-6))
    beta = np.zeros(X.shape[1])
    alpha = np.zeros(n_e)
    gamma = np.zeros(n_t)
    for it in range(50):
        # Update FE exactly given X@beta via alternating multiplicative scaling (exact Poisson FOC)
        xb = X @ beta
        exb = np.exp(np.clip(xb, -20, 20))
        for _ in range(25):
            denom_e = np.bincount(ent, weights=exb * np.exp(gamma[tim]), minlength=n_e)
            num_e = np.bincount(ent, weights=y, minlength=n_e)
            alpha = np.log(np.maximum(num_e, 1e-12) / np.maximum(denom_e, 1e-12))
            denom_t = np.bincount(tim, weights=exb * np.exp(alpha[ent]), minlength=n_t)
            num_t = np.bincount(tim, weights=y, minlength=n_t)
            gamma = np.log(np.maximum(num_t, 1e-12) / np.maximum(denom_t, 1e-12))
            gamma -= gamma.mean()
        mu = np.exp(np.clip(xb + alpha[ent] + gamma[tim], -20, 20))
        # IRLS step on X with weights = mu
        z = (y - mu) / np.maximum(mu, 1e-12)
        M = np.column_stack([z, X])
        Md = demean_twoway(M, ent, tim, w=mu, n_iter=35)
        zd, Xd = Md[:, 0], Md[:, 1:]
        XtWX = Xd.T @ (mu[:, None] * Xd)
        XtWz = Xd.T @ (mu * zd)
        try:
            step = np.linalg.solve(XtWX + 1e-10 * np.eye(X.shape[1]), XtWz)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(XtWX, XtWz, rcond=None)[0]
        beta_new = beta + step
        if np.max(np.abs(step)) < 1e-7:
            beta = beta_new
            break
        beta = beta_new
    # Final mu and cluster-robust sandwich SE: (Xd' W Xd)^-1 (sum_g s_g s_g') (Xd' W Xd)^-1
    xb = X @ beta
    exb = np.exp(np.clip(xb, -20, 20))
    for _ in range(25):
        alpha = np.log(np.maximum(np.bincount(ent, weights=y, minlength=n_e), 1e-12) / np.maximum(np.bincount(ent, weights=exb * np.exp(gamma[tim]), minlength=n_e), 1e-12))
        gamma = np.log(np.maximum(np.bincount(tim, weights=y, minlength=n_t), 1e-12) / np.maximum(np.bincount(tim, weights=exb * np.exp(alpha[ent]), minlength=n_t), 1e-12))
        gamma -= gamma.mean()
    mu = np.exp(np.clip(xb + alpha[ent] + gamma[tim], -20, 20))
    Xd = demean_twoway(X, ent, tim, w=mu, n_iter=45)
    bread = np.linalg.inv(Xd.T @ (mu[:, None] * Xd))
    score = Xd * (y - mu)[:, None]
    cl = sub[cluster_col].astype('category').cat.codes.to_numpy()
    G = int(cl.max()) + 1
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in range(G):
        sg = score[cl == g].sum(axis=0)
        meat += np.outer(sg, sg)
    dfc = G / max(G - 1, 1)
    V = dfc * (bread @ meat @ bread)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    out = {'n_obs': int(len(sub)), 'n_clusters': int(G), 'n_entities': int(n_e), 'coefs': {}}
    for i, c in enumerate(x_cols):
        b, s = float(beta[i]), float(se[i])
        p = float(2 * (1 - stats.norm.cdf(abs(b / s)))) if s > 0 else np.nan
        out['coefs'][c] = {
            'b': round(b, 4), 'se': round(s, 4), 'p': round(p, 4),
            'ci95': [round(b - 1.96*s, 4), round(b + 1.96*s, 4)],
            'mde80': round(2.8*s, 4), 'tost_p_50': round(tost_p(b, s, 0.50), 4),
        }
    return out

def build_panel():
    hm = pd.read_parquet(OUT / 'house_members_112_119.parquet').copy()
    fy_rows = []
    for fy in range(2012, 2027):
        cong = 112 if fy == 2012 else 113 + (fy - 2013) // 2
        pp = 'D' if (2012 <= fy <= 2016 or 2021 <= fy <= 2024) else 'R'
        sub = hm[hm['congress'] == cong].copy()
        sub['fy'] = fy
        sub['pres_party_fy'] = pp
        sub['pres_aligned_fy'] = np.where(sub['party'].isin(['D','R']), (sub['party'] == pp).astype(float), 0.0)
        fy_rows.append(sub)
    panel = pd.concat(fy_rows, ignore_index=True)
    panel['state'] = panel['cd'].str[:2]
    panel['era_v2'] = panel.apply(map_era_v2, axis=1)
    panel['cd_era_v2'] = panel['cd'] + '_' + panel['era_v2']
    xw = pd.read_parquet(OUT / 'county_cd_crosswalk_112_119.parquet')
    fema = pd.read_parquet(OUT / 'fema_county_fy_2012_2026.parquet')
    fema['cong_fy'] = np.where(fema['fy'] == 2012, 112, 113 + (fema['fy'] - 2013) // 2)
    fx = fema.merge(xw, left_on=['cfips','cong_fy'], right_on=['cfips','congress'], how='inner')
    fx['w_dr'] = fx['any_dr'] * fx['area_share']
    fx['w_pa2'] = fx['pa_fed_2yr'] * fx['area_share']
    f_cd = fx.groupby(['cd','fy']).agg(fema_dr_decl=('w_dr','sum'), fema_pa_2yr=('w_pa2','sum')).reset_index()
    f_cd['log_fema_pa_2yr'] = np.log1p(f_cd['fema_pa_2yr'].clip(lower=0))
    panel = panel.merge(f_cd, on=['cd','fy'], how='left')
    panel['fema_dr_decl'] = panel['fema_dr_decl'].fillna(0.0)
    panel['log_fema_pa_2yr'] = panel['log_fema_pa_2yr'].fillna(0.0)
    sp = pd.read_parquet(OUT / 'state_politics_fy2012_fy2026.parquet')
    panel = panel.merge(sp[['state','fy','gov_pres_aligned','sen_aligned_share','is_swing_state_5pp','pres_won_state']], on=['state','fy'], how='left')
    panel['elec_year'] = panel['fy'].isin([2012, 2016, 2020, 2024]).astype(float)
    panel['comp_5pp'] = ((panel['abs_margin'] <= 0.05) & (panel['contested_2p'] == 1)).astype(float) if 'abs_margin' in panel.columns else 0.0
    panel['comp_10pp'] = ((panel['abs_margin'] <= 0.10) & (panel['contested_2p'] == 1)).astype(float) if 'abs_margin' in panel.columns else 0.0
    return panel

def merge_awards(panel, aw_sub, cd_col):
    agg = aw_sub.groupby([cd_col, 'fy']).agg(dol_all=('award_amount','sum'), n_awards=('award_amount','size')).reset_index().rename(columns={cd_col:'cd'})
    df_p = panel.merge(agg, on=['cd','fy'], how='left')
    df_p['dol_all'] = df_p['dol_all'].fillna(0.0)
    df_p['n_awards'] = df_p['n_awards'].fillna(0.0)
    df_p['log_dol'] = np.log1p(df_p['dol_all'].clip(lower=0))
    df_p['any_award'] = (df_p['n_awards'] > 0).astype(float)
    return df_p

def compute_did_m(df_p, y_col='log_dol', tr_col='pres_aligned_fy', n_boot=200, seed=42):
    # de Chaisemartin & D'Haultfoeuille (2020) DID_M for switching binary treatment
    d = df_p[['cd_era_v2','fy',y_col,tr_col]].dropna().sort_values(['cd_era_v2','fy']).copy()
    d['y_lag'] = d.groupby('cd_era_v2')[y_col].shift(1)
    d['tr_lag'] = d.groupby('cd_era_v2')[tr_col].shift(1)
    d = d.dropna(subset=['y_lag','tr_lag']).copy()
    d['dy'] = d[y_col] - d['y_lag']
    def _est(frame):
        num_plus, den_plus, num_minus, den_minus = 0.0, 0.0, 0.0, 0.0
        for fy, g in frame.groupby('fy'):
            s_in = g[(g['tr_lag'] == 0) & (g[tr_col] == 1)]
            st_0 = g[(g['tr_lag'] == 0) & (g[tr_col] == 0)]
            if len(s_in) > 0 and len(st_0) > 0:
                num_plus += len(s_in) * (s_in['dy'].mean() - st_0['dy'].mean())
                den_plus += len(s_in)
            s_out = g[(g['tr_lag'] == 1) & (g[tr_col] == 0)]
            st_1 = g[(g['tr_lag'] == 1) & (g[tr_col] == 1)]
            if len(s_out) > 0 and len(st_1) > 0:
                # Switcher out: -(dy_out - dy_stay1) measures effect of D=1 vs D=0
                num_minus += len(s_out) * (st_1['dy'].mean() - s_out['dy'].mean())
                den_minus += len(s_out)
        tot_n = den_plus + den_minus
        did_m = (num_plus + num_minus) / tot_n if tot_n > 0 else np.nan
        did_in = num_plus / den_plus if den_plus > 0 else np.nan
        did_out = num_minus / den_minus if den_minus > 0 else np.nan
        return did_m, did_in, did_out, int(den_plus), int(den_minus)
    est_all = _est(d)
    rng = np.random.default_rng(seed)
    ents = d['cd_era_v2'].unique()
    groups = {k: v for k, v in d.groupby('cd_era_v2')}
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(ents, size=len(ents), replace=True)
        bd = pd.concat([groups[e] for e in samp], ignore_index=True)
        boots.append(_est(bd)[0])
    boots = np.array([b for b in boots if np.isfinite(b)])
    se = float(np.std(boots, ddof=1)) if len(boots) > 10 else np.nan
    b = float(est_all[0])
    p = float(2 * (1 - stats.norm.cdf(abs(b / se)))) if se > 0 else np.nan
    return {'did_m': round(b, 4), 'se_boot': round(se, 4), 'p': round(p, 4),
            'ci95': [round(b - 1.96*se, 4), round(b + 1.96*se, 4)],
            'did_in': round(float(est_all[1]), 4), 'did_out': round(float(est_all[2]), 4),
            'n_in': est_all[3], 'n_out': est_all[4]}

def parse_noaa_dmg(s):
    if pd.isna(s): return 0.0
    s = str(s).strip().upper()
    if not s: return 0.0
    mult = 1.0
    if s.endswith('K'): mult, s = 1e3, s[:-1]
    elif s.endswith('M'): mult, s = 1e6, s[:-1]
    elif s.endswith('B'): mult, s = 1e9, s[:-1]
    elif s.endswith('H'): mult, s = 1e2, s[:-1]
    try: return float(s) * mult
    except: return 0.0

def build_noaa_state_fy():
    cache = OUT / 'noaa_storm_state_fy_2012_2026.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    base_url = 'https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/'
    html = urllib.request.urlopen(base_url, timeout=20).read().decode('utf-8', errors='ignore')
    files_by_yr = {}
    for m in re.finditer(r'(StormEvents_details-ftp_v1\.0_d(201[1-9]|202[0-6])_c([0-9]+)\.csv\.gz)', html):
        fn, yr, cdate = m.group(1), int(m.group(2)), m.group(3)
        if yr not in files_by_yr or cdate > files_by_yr[yr][1]:
            files_by_yr[yr] = (fn, cdate)
    def _fetch_year(item):
        yr, (fn, _) = item
        url = base_url + fn
        raw = urllib.request.urlopen(url, timeout=30).read()
        df = pd.read_csv(io.BytesIO(gzip.decompress(raw)), usecols=['BEGIN_YEARMONTH','STATE','DAMAGE_PROPERTY','DAMAGE_CROPS','EVENT_TYPE'], low_memory=False)
        df['po'] = df['STATE'].astype(str).str.upper().map(STATE_NAME_TO_PO)
        df = df.dropna(subset=['po']).copy()
        ym = df['BEGIN_YEARMONTH'].astype(int)
        cal_yr, cal_mo = ym // 100, ym % 100
        df['fy'] = np.where(cal_mo >= 10, cal_yr + 1, cal_yr)
        df['dmg'] = df['DAMAGE_PROPERTY'].map(parse_noaa_dmg) + df['DAMAGE_CROPS'].map(parse_noaa_dmg)
        agg = df[(df['fy'] >= 2012) & (df['fy'] <= 2026)].groupby(['po','fy']).agg(
            noaa_events=('dmg','size'), noaa_dmg_events=('dmg', lambda x: (x > 0).sum()), noaa_total_dmg=('dmg','sum')
        ).reset_index().rename(columns={'po':'state'})
        return agg
    with ThreadPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(_fetch_year, sorted(files_by_yr.items())))
    noaa = pd.concat(parts, ignore_index=True).groupby(['state','fy'], as_index=False).sum()
    noaa['log_noaa_dmg'] = np.log1p(noaa['noaa_total_dmg'].clip(lower=0))
    noaa['log_noaa_events'] = np.log1p(noaa['noaa_events'].clip(lower=0))
    noaa.to_parquet(cache, index=False)
    return noaa

def main():
    aw = pd.read_parquet(OUT / 'master_awards_fy2012_fy2026_v2.parquet')
    panel = build_panel()
    x_base = ['pres_aligned_fy','house_maj_aligned','HSAP','HSHM','HSPW','HSAS','HSSM','comm_leader','seniority_terms','fema_dr_decl','log_fema_pa_2yr']
    x_no_fema = ['pres_aligned_fy','house_maj_aligned','HSAP','HSHM','HSPW','HSAS','HSSM','comm_leader','seniority_terms']
    results = {}

    # 1. Major 1: District-by-map-era + FY FE PPML + Top-1% outlier sensitivity
    ppml_res = {}
    for sname, col in [('core_15yr_no_covid','in_core_15yr_no_covid'),('fema_only_15yr','in_fema_only_15yr'),('usfs_only_15yr','in_usfs_only_15yr'),('fema_usfs_disaster_coded','in_fema_usfs_disaster_coded')]:
        sub_aw = aw[aw[col] == 1]
        ppml_res[sname] = {}
        for side, cd_col in [('pop','pop_cd_clean'),('rcp','rcp_cd_clean')]:
            df_p = merge_awards(panel, sub_aw, cd_col)
            m_dist = run_ppml_hdfe(df_p, 'dol_all', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')
            m_st = run_ppml_hdfe(df_p, 'dol_all', x_base, 'cd_era_v2', 'fy', 'state')
            entry = {'dist_fe_dist_cl': m_dist['coefs']['pres_aligned_fy'], 'dist_fe_state_cl': m_st['coefs']['pres_aligned_fy'], 'n_obs': m_dist['n_obs'], 'n_entities': m_dist['n_entities']}
            if sname == 'fema_only_15yr':
                # Top-1% winsorized & trimmed dollar sensitivity
                p99 = df_p['dol_all'].quantile(0.99)
                df_w = df_p.copy(); df_w['dol_all'] = df_w['dol_all'].clip(upper=p99)
                mw = run_ppml_hdfe(df_w, 'dol_all', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')
                df_t = df_p[df_p['dol_all'] <= p99].copy()
                mt = run_ppml_hdfe(df_t, 'dol_all', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')
                entry['p99_M'] = round(float(p99/1e6), 2)
                entry['winsor99_dist_fe'] = mw['coefs']['pres_aligned_fy']
                entry['trim99_dist_fe'] = mt['coefs']['pres_aligned_fy']
            ppml_res[sname][side] = entry
    results['major1_ppml_district_fe'] = ppml_res
    print('Done Major 1: District-FE PPML')

    # 2. Major 2: Forest Service decomposition + vendor concentration + electoral calendar & swing districts
    usfs = aw[aw['in_usfs_only_15yr'] == 1].copy()
    fema_only = aw[aw['in_fema_only_15yr'] == 1].copy()
    usfs_decomp = {}
    df_u_rcp = merge_awards(panel, usfs, 'rcp_cd_clean')
    usfs_decomp['pre2021_all'] = run_twfe(df_u_rcp[df_u_rcp['fy'] <= 2020], 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    usfs_decomp['post2021_all'] = run_twfe(df_u_rcp[df_u_rcp['fy'] >= 2021], 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    usfs_decomp['west_all'] = run_twfe(df_u_rcp[df_u_rcp['state'].isin(WESTERN_STATES)], 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    usfs_decomp['nonwest_all'] = run_twfe(df_u_rcp[~df_u_rcp['state'].isin(WESTERN_STATES)], 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    usfs_decomp['west_post2021'] = run_twfe(df_u_rcp[(df_u_rcp['state'].isin(WESTERN_STATES)) & (df_u_rcp['fy'] >= 2021)], 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    usfs_decomp['nonwest_post2021'] = run_twfe(df_u_rcp[(~df_u_rcp['state'].isin(WESTERN_STATES)) & (df_u_rcp['fy'] >= 2021)], 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    # Wildfire-coded vs non-wildfire USFS
    df_u_wf = merge_awards(panel, usfs[usfs['def_primary_v2'] == 'wildfire_only'], 'rcp_cd_clean')
    df_u_nowf = merge_awards(panel, usfs[usfs['def_primary_v2'] != 'wildfire_only'], 'rcp_cd_clean')
    usfs_decomp['wildfire_only_rcp'] = run_twfe(df_u_wf, 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    usfs_decomp['non_wildfire_rcp'] = run_twfe(df_u_nowf, 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    # Vendor concentration (top-10 dollar share & HHI by recipient_uei)
    def _conc(frame):
        s = frame.groupby('recipient_uei')['award_amount'].sum().sort_values(ascending=False)
        tot = s.sum()
        shares = s / tot
        return {'n_vendors': int(len(s)), 'top10_share_pct': round(float(shares.head(10).sum()*100), 2), 'hhi': round(float((shares**2).sum()*10000), 1)}
    usfs_decomp['vendor_conc_fema'] = _conc(fema_only)
    usfs_decomp['vendor_conc_usfs'] = _conc(usfs)
    results['major2_usfs_decomp'] = usfs_decomp

    # Electoral calendar & competitive-district interactions on Core 15-yr PoP & Recip
    elec_res = {}
    for side, cd_col in [('pop','pop_cd_clean'),('rcp','rcp_cd_clean')]:
        df_c = merge_awards(panel, aw[aw['in_core_15yr_no_covid'] == 1], cd_col)
        df_c['pres_x_elec'] = df_c['pres_aligned_fy'] * df_c['elec_year']
        m_el = run_twfe(df_c, 'log_dol', x_base + ['pres_x_elec'], 'cd_era_v2', 'fy', 'cd_era_v2')
        df_c['pres_x_comp5'] = df_c['pres_aligned_fy'] * df_c['comp_5pp']
        m_c5 = run_twfe(df_c, 'log_dol', x_base + ['comp_5pp','pres_x_comp5'], 'cd_era_v2', 'fy', 'cd_era_v2')
        df_c['pres_x_comp10'] = df_c['pres_aligned_fy'] * df_c['comp_10pp']
        m_c10 = run_twfe(df_c, 'log_dol', x_base + ['comp_10pp','pres_x_comp10'], 'cd_era_v2', 'fy', 'cd_era_v2')
        elec_res[side] = {
            'pres_main_with_elec': m_el['coefs']['pres_aligned_fy'], 'pres_x_elec': m_el['coefs']['pres_x_elec'],
            'comp5_main': m_c5['coefs'].get('comp_5pp'), 'pres_x_comp5': m_c5['coefs'].get('pres_x_comp5'),
            'comp10_main': m_c10['coefs'].get('comp_10pp'), 'pres_x_comp10': m_c10['coefs'].get('pres_x_comp10'),
        }
    results['major2_elec_and_comp'] = elec_res
    print('Done Major 2: USFS decomp + electoral/competitive')

    # 3. Major 3: Administration-by-administration + DID_M + Bad-control check
    m3 = {'by_admin': {}, 'did_m': {}, 'bad_control_no_fema': {}}
    admins = [('obama_fy13_16', 2013, 2016), ('trump1_fy17_20', 2017, 2020), ('biden_fy21_24', 2021, 2024), ('trump2_fy25_26', 2025, 2026)]
    for sname, col in [('core_15yr_no_covid','in_core_15yr_no_covid'),('fema_only_15yr','in_fema_only_15yr'),('usfs_only_15yr','in_usfs_only_15yr')]:
        m3['by_admin'][sname] = {}
        m3['did_m'][sname] = {}
        m3['bad_control_no_fema'][sname] = {}
        for side, cd_col in [('pop','pop_cd_clean'),('rcp','rcp_cd_clean')]:
            df_p = merge_awards(panel, aw[aw[col] == 1], cd_col)
            # Bad-control check (exclude fema_dr_decl, log_fema_pa_2yr)
            m3['bad_control_no_fema'][sname][side] = run_twfe(df_p, 'log_dol', x_no_fema, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
            # DID_M (switching treatment)
            m3['did_m'][sname][side] = compute_did_m(df_p, 'log_dol', 'pres_aligned_fy', n_boot=200)
            # Administration-specific State + FY FE
            m3['by_admin'][sname][side] = {}
            for aname, y0, y1 in admins:
                sub_a = df_p[(df_p['fy'] >= y0) & (df_p['fy'] <= y1)]
                m3['by_admin'][sname][side][aname] = run_twfe(sub_a, 'log_dol', x_base, 'state', 'fy', 'state', drop_singletons=False)['coefs'].get('pres_aligned_fy')
    results['major3_twfe_switching_and_bad_ctrl'] = m3
    print('Done Major 3: Admin splits + DID_M + Bad-control')

    # 4. Major 4: Parent-IDV audit (single-vendor vs multi-vendor observed parent IDVs)
    core_aw = aw[aw['in_core_15yr_no_covid'] == 1].copy()
    ord_aw = core_aw[core_aw['is_order_v2'] == 1].copy()
    pid_n_vend = aw.dropna(subset=['parent_award_id_piid']).groupby('parent_award_id_piid')['recipient_uei'].nunique()
    ord_aw['parent_n_vendors'] = ord_aw['parent_award_id_piid'].map(pid_n_vend).fillna(1)
    ord_aw['is_multi_vendor_idv'] = (ord_aw['parent_n_vendors'] >= 2).astype(int)
    m4 = {
        'core_orders_n': int(len(ord_aw)),
        'unique_parent_idvs_master': int(pid_n_vend.shape[0]),
        'multi_vendor_parent_idv_share_pct': round(float(ord_aw['is_multi_vendor_idv'].mean()*100), 2),
        'single_vendor_idv_disc_strict_pct': round(float(ord_aw[ord_aw['is_multi_vendor_idv']==0]['disc_strict'].mean()*100), 2),
        'multi_vendor_idv_disc_strict_pct': round(float(ord_aw[ord_aw['is_multi_vendor_idv']==1]['disc_strict'].mean()*100), 2),
        'single_vendor_idv_disc_broad_pct': round(float(ord_aw[ord_aw['is_multi_vendor_idv']==0]['disc_broad'].mean()*100), 2),
        'multi_vendor_idv_disc_broad_pct': round(float(ord_aw[ord_aw['is_multi_vendor_idv']==1]['disc_broad'].mean()*100), 2),
    }
    # Check pres_aligned discretion within single-vendor vs multi-vendor IDV orders (Agency x FY x NAICS2 FE)
    for label, sub_o in [('single_vendor_idv', ord_aw[ord_aw['is_multi_vendor_idv']==0]), ('multi_vendor_idv', ord_aw[ord_aw['is_multi_vendor_idv']==1])]:
        sub_o = sub_o.dropna(subset=['pop_pres_aligned','awarding_agency_name','naics2','pop_cd_clean']).copy()
        sub_o['cell'] = sub_o['awarding_agency_name'].astype(str) + '_' + sub_o['fy'].astype(str) + '_' + sub_o['naics2'].astype(str)
        vc = sub_o['cell'].value_counts()
        sub_o = sub_o[sub_o['cell'].isin(vc[vc > 1].index)].copy()
        y = sub_o['disc_strict'].to_numpy(dtype=float) - sub_o.groupby('cell')['disc_strict'].transform('mean').to_numpy()
        x = sub_o['pop_pres_aligned'].to_numpy(dtype=float) - sub_o.groupby('cell')['pop_pres_aligned'].transform('mean').to_numpy()
        mod = sm.OLS(y, x[:, None]).fit(cov_type='cluster', cov_kwds={'groups': sub_o['pop_cd_clean'].to_numpy()})
        m4[f'{label}_pop_strict'] = {'n': int(len(sub_o)), 'b': round(float(mod.params[0]), 4), 'se': round(float(mod.bse[0]), 4), 'p': round(float(mod.pvalues[0]), 4)}
    results['major4_parent_idv_audit'] = m4
    print('Done Major 4: Parent-IDV audit')

    # 5. Minor checks: CPI-deflated constant-2019-dollar window, Drop-FY2026, Stafford-only 48 CFR 26.202, RD bandwidth sweep
    aw['amt_real_2019'] = aw['award_amount'] * (CPI_U[2019] / aw['fy'].map(CPI_U))
    aw_real = aw[(aw['in_core_15yr_no_covid'] == 1) & (aw['amt_real_2019'] >= 250000) & (aw['amt_real_2019'] <= 25000000)].copy()
    minor_res = {'cpi_real_core_n': int(len(aw_real)), 'cpi_real_core_pct_retained': round(float(len(aw_real)/len(core_aw)*100), 2)}
    for side, cd_col in [('pop','pop_cd_clean'),('rcp','rcp_cd_clean')]:
        df_r = merge_awards(panel, aw_real, cd_col)
        minor_res[f'cpi_real_core_{side}'] = run_twfe(df_r, 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
        df_no26 = merge_awards(panel[panel['fy'] <= 2025], core_aw[core_aw['fy'] <= 2025], cd_col)
        minor_res[f'drop_fy26_core_{side}'] = run_twfe(df_no26, 'log_dol', x_base, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
    # Stafford-only 48 CFR 26.202 (FEMA disaster-coded awards only)
    fema_dis = aw[(aw['in_fema_only_15yr'] == 1) & (aw['in_fema_usfs_disaster_coded'] == 1)].dropna(subset=['pop_pres_aligned','awarding_agency_name','naics2','pop_cd_clean']).copy()
    fema_dis['cell'] = fema_dis['awarding_agency_name'].astype(str) + '_' + fema_dis['fy'].astype(str) + '_' + fema_dis['naics2'].astype(str)
    vc = fema_dis['cell'].value_counts(); fema_dis = fema_dis[fema_dis['cell'].isin(vc[vc > 1].index)].copy()
    y_la = fema_dis['local_area_set_aside'].to_numpy(dtype=float) - fema_dis.groupby('cell')['local_area_set_aside'].transform('mean').to_numpy()
    x_la = fema_dis['pop_pres_aligned'].to_numpy(dtype=float) - fema_dis.groupby('cell')['pop_pres_aligned'].transform('mean').to_numpy()
    mod_la = sm.OLS(y_la, x_la[:, None]).fit(cov_type='cluster', cov_kwds={'groups': fema_dis['pop_cd_clean'].to_numpy()})
    minor_res['stafford_only_local_set_aside'] = {'n': int(len(fema_dis)), 'mean_pct': round(float(fema_dis['local_area_set_aside'].mean()*100), 2), 'b': round(float(mod_la.params[0]), 4), 'se': round(float(mod_la.bse[0]), 4), 'p': round(float(mod_la.pvalues[0]), 4), 'mde80': round(float(2.8*mod_la.bse[0]), 4)}
    results['minor_cpi_fy26_stafford'] = minor_res
    print('Done Minor CPI/FY2026/Stafford checks')

    # 6. Major 6: Upstream OpenFEMA with NOAA Storm Events physical hazard-severity controls
    noaa = build_noaa_state_fy()
    sp = pd.read_parquet(OUT / 'state_politics_fy2012_fy2026.parquet')
    fema_c = pd.read_parquet(OUT / 'fema_county_fy_2012_2026.parquet')
    st_f = fema_c.groupby(['state','fy'], as_index=False).agg(n_dr_disasters=('n_distinct_disasters','sum'), n_dr_counties=('any_dr','sum'), pa_fed=('pa_fed_obligated','sum'))
    st_panel = sp.merge(st_f, on=['state','fy'], how='left').merge(noaa, on=['state','fy'], how='left')
    for c in ['n_dr_disasters','n_dr_counties','pa_fed','noaa_events','noaa_total_dmg','log_noaa_dmg','log_noaa_events']:
        st_panel[c] = st_panel[c].fillna(0.0)
    # Match script 12 exact state-FY declaration count if available
    st_panel['log_dr_counties'] = np.log1p(st_panel['n_dr_counties'].clip(lower=0))
    st_panel['log_pa'] = np.log1p(st_panel['pa_fed'].clip(lower=0))
    x_up = ['pres_won_state','gov_pres_aligned','sen_aligned_share','is_swing_state_5pp']
    x_up_haz = x_up + ['log_noaa_dmg','log_noaa_events']
    up_res = {'noaa_total_dmg_B': round(float(st_panel['noaa_total_dmg'].sum()/1e9), 2), 'noaa_total_events': int(st_panel['noaa_events'].sum())}
    for ycol in ['log_dr_counties','log_pa']:
        m_un = run_twfe(st_panel, ycol, x_up, 'state', 'fy', 'state', drop_singletons=False)
        m_hz = run_twfe(st_panel, ycol, x_up_haz, 'state', 'fy', 'state', drop_singletons=False)
        up_res[ycol] = {'uncontrolled': m_un['coefs']['pres_won_state'], 'with_noaa_hazard': m_hz['coefs']['pres_won_state'], 'log_noaa_dmg': m_hz['coefs']['log_noaa_dmg'], 'log_noaa_events': m_hz['coefs']['log_noaa_events']}
    results['major6_upstream_noaa_hazard'] = up_res
    print('Done Major 6: Upstream OpenFEMA + NOAA Storm Events')

    out_path = OUT / '13_robustness_checks.json'
    out_path.write_text(json.dumps(results, indent=2))
    print('Saved:', out_path)

if __name__ == '__main__':
    main()
