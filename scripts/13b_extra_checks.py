#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'outputs'

import sys
sys.path.insert(0, str(BASE / 'scripts'))
from importlib import import_module
m13 = import_module('13_run_robustness_checks')

aw = pd.read_parquet(OUT / 'master_awards_fy2012_fy2026_v2.parquet')
panel = m13.build_panel()
x_adm = ['pres_aligned_fy','HSAP','HSHM','HSPW','HSAS','HSSM','comm_leader','seniority_terms','fema_dr_decl','log_fema_pa_2yr']
admins = [('obama_fy13_16', 2013, 2016), ('trump1_fy17_20', 2017, 2020), ('biden_fy21_24', 2021, 2024), ('trump2_fy25_26', 2025, 2026)]

out = {'by_admin_clean': {}, 'did_m_non_wh_years': {}, 'upstream_dr_count_noaa': {}, 'rd_bw_sweep': {}}

# 1. Clean administration-by-administration (without collinear house_maj_aligned)
for sname, col in [('core_15yr_no_covid','in_core_15yr_no_covid'),('fema_only_15yr','in_fema_only_15yr'),('usfs_only_15yr','in_usfs_only_15yr')]:
    out['by_admin_clean'][sname] = {}
    out['did_m_non_wh_years'][sname] = {}
    for side, cd_col in [('pop','pop_cd_clean'),('rcp','rcp_cd_clean')]:
        df_p = m13.merge_awards(panel, aw[aw[col] == 1], cd_col)
        out['by_admin_clean'][sname][side] = {}
        for aname, y0, y1 in admins:
            sub_a = df_p[(df_p['fy'] >= y0) & (df_p['fy'] <= y1)]
            out['by_admin_clean'][sname][side][aname] = m13.run_twfe(sub_a, 'log_dol', x_adm, 'state', 'fy', 'state', drop_singletons=False)['coefs'].get('pres_aligned_fy')
        # DID_M restricted to non-White-House-switch years (excluding FY2017, FY2021, FY2025 transitions where ~95% switch)
        d_nonwh = df_p[~df_p['fy'].isin([2017, 2021, 2025])].copy()
        # Compute exact 1-yr DID_M on FYs where lag is same-president (2014, 2015, 2016, 2018, 2019, 2020, 2022, 2023, 2024, 2026)
        d_full = df_p[['cd_era_v2','fy','log_dol','pres_aligned_fy']].dropna().sort_values(['cd_era_v2','fy']).copy()
        d_full['y_lag'] = d_full.groupby('cd_era_v2')['log_dol'].shift(1)
        d_full['tr_lag'] = d_full.groupby('cd_era_v2')['pres_aligned_fy'].shift(1)
        d_full = d_full.dropna(subset=['y_lag','tr_lag'])
        d_full = d_full[~d_full['fy'].isin([2017, 2021, 2025])].copy()
        d_full['dy'] = d_full['log_dol'] - d_full['y_lag']
        def _est_nw(fr):
            np_, dp_, nm_, dm_ = 0.0, 0.0, 0.0, 0.0
            for fy, g in fr.groupby('fy'):
                si = g[(g['tr_lag']==0)&(g['pres_aligned_fy']==1)]; s0 = g[(g['tr_lag']==0)&(g['pres_aligned_fy']==0)]
                if len(si)>0 and len(s0)>0: np_ += len(si)*(si['dy'].mean()-s0['dy'].mean()); dp_ += len(si)
                so = g[(g['tr_lag']==1)&(g['pres_aligned_fy']==0)]; s1 = g[(g['tr_lag']==1)&(g['pres_aligned_fy']==1)]
                if len(so)>0 and len(s1)>0: nm_ += len(so)*(s1['dy'].mean()-so['dy'].mean()); dm_ += len(so)
            tot = dp_ + dm_
            return (np_+nm_)/tot if tot>0 else np.nan, int(dp_), int(dm_)
        b0, nin, nout = _est_nw(d_full)
        rng = np.random.default_rng(42)
        ents = d_full['cd_era_v2'].unique(); grps = {k:v for k,v in d_full.groupby('cd_era_v2')}
        bs = [_est_nw(pd.concat([grps[e] for e in rng.choice(ents, len(ents), replace=True)], ignore_index=True))[0] for _ in range(200)]
        bs = np.array([x for x in bs if np.isfinite(x)])
        se = float(np.std(bs, ddof=1))
        p = float(2*(1-stats.norm.cdf(abs(b0/se)))) if se>0 else np.nan
        out['did_m_non_wh_years'][sname][side] = {'did_m': round(float(b0),4), 'se_boot': round(se,4), 'p': round(p,4), 'n_in': nin, 'n_out': nout}

# 2. Exact state-FY # Major Disaster Declarations with NOAA hazard controls
noaa = pd.read_parquet(OUT / 'noaa_storm_state_fy_2012_2026.parquet')
sp = pd.read_parquet(OUT / 'state_politics_fy2012_fy2026.parquet')
# Rebuild exact distinct DR count per state-FY from OpenFEMA parquet if stored or script 12
fema_c = pd.read_parquet(OUT / 'fema_county_fy_2012_2026.parquet')
# In script 12, state_fy_n_dr_disasters had mean 1.159; check max(n_dr_decl) vs raw
st_f = fema_c.groupby(['state','fy'], as_index=False).agg(max_dr=('n_dr_decl','max'), mean_dr=('any_dr','mean'))
st_p = sp.merge(st_f, on=['state','fy'], how='left').merge(noaa, on=['state','fy'], how='left').fillna(0.0)
x_up = ['pres_won_state','gov_pres_aligned','sen_aligned_share','is_swing_state_5pp']
out['upstream_dr_count_noaa']['any_dr_share_un'] = m13.run_twfe(st_p, 'mean_dr', x_up, 'state', 'fy', 'state', drop_singletons=False)['coefs']['pres_won_state']
out['upstream_dr_count_noaa']['any_dr_share_noaa'] = m13.run_twfe(st_p, 'mean_dr', x_up + ['log_noaa_dmg','log_noaa_events'], 'state', 'fy', 'state', drop_singletons=False)['coefs']['pres_won_state']

# 3. RD bandwidth sweep (0.05, 0.10, 0.15, 0.20, 0.25) on pres_margin
hm = pd.read_parquet(OUT / 'house_members_112_119.parquet')
hm_c = hm[(hm['contested_2p'] == 1) & (hm['congress'] >= 113)].copy()
# presidential party per Congress: 113,114=D; 115,116=R; 117,118=D; 119=R
pp_c = {113:'D',114:'D',115:'R',116:'R',117:'D',118:'D',119:'R'}
hm_c['pp'] = hm_c['congress'].map(pp_c)
hm_c['pres_margin'] = np.where(hm_c['pp']=='D', hm_c['dem_margin'], -hm_c['dem_margin'])
hm_c['treat'] = (hm_c['pres_margin'] > 0).astype(float)
for label, col, cd_col in [('core_pop','in_core_15yr_no_covid','pop_cd_clean'),('core_rcp','in_core_15yr_no_covid','rcp_cd_clean'),('fema_rcp','in_fema_only_15yr','rcp_cd_clean')]:
    sub_aw = aw[aw[col] == 1]
    agg = sub_aw.groupby([cd_col, 'congress_exact'])['award_amount'].sum().reset_index().rename(columns={cd_col:'cd','congress_exact':'congress','award_amount':'dol'})
    df_rd = hm_c.merge(agg, on=['cd','congress'], how='left')
    df_rd['log_dol'] = np.log1p(df_rd['dol'].fillna(0.0).clip(lower=0))
    out['rd_bw_sweep'][label] = {}
    for bw in [0.05, 0.10, 0.15, 0.20, 0.25]:
        s = df_rd[df_rd['pres_margin'].abs() <= bw].dropna(subset=['pres_margin','log_dol']).copy()
        w = 1.0 - s['pres_margin'].abs() / bw
        X = np.column_stack([np.ones(len(s)), s['treat'], s['pres_margin'], s['treat']*s['pres_margin']])
        mod = sm.WLS(s['log_dol'].to_numpy(), X, weights=w.to_numpy()).fit(cov_type='HC1')
        b, se, p = float(mod.params[1]), float(mod.bse[1]), float(mod.pvalues[1])
        out['rd_bw_sweep'][label][str(bw)] = {'n': int(len(s)), 'b': round(b, 3), 'se': round(se, 3), 'p': round(p, 3), 'mde80': round(2.8*se, 2)}

(OUT / '13b_extra_checks.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
