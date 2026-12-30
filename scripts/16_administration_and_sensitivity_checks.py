#!/usr/bin/env python3
"""
Administration-specific and sensitivity checks for United States federal emergency procurement.

1. District-by-map-era FE administration-specific estimates (alignment x administration interactions)
   for log dollars and PPML, with top-1% winsorization and trimming, district- and state-clustered SEs,
   plus the within-administration State + FY FE splits for comparison.
2. Switching estimator (de Chaisemartin & D'Haultfoeuille DID_M): unrestricted and restricted to
   non-presidential-transition years, with switcher counts and year-by-year switcher cells.
3. Forest Service split by PSC F003 (Forest/Range Fire Suppression/Presuppression Services) versus
   non-F003, with the FY2021+ wildfire DEF-code split as a secondary cross-check.
4. Bad-control sensitivity: headline district-FE log and PPML models without contemporaneous FEMA
   declaration and Public Assistance controls, including winsorized/trimmed PPML.
5. Count and dollar share of awards above the $25 million upper bound, from uncapped USAspending pulls.
"""
import json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"
sys.path.insert(0, str(BASE / "scripts"))
from importlib import import_module
m13 = import_module("13_run_robustness_checks")

X_BASE = ['pres_aligned_fy', 'house_maj_aligned', 'HSAP', 'HSHM', 'HSPW', 'HSAS', 'HSSM',
          'comm_leader', 'seniority_terms', 'fema_dr_decl', 'log_fema_pa_2yr']
X_NOFEMA = [c for c in X_BASE if c not in ('fema_dr_decl', 'log_fema_pa_2yr')]
ADMINS = [('obama_fy12_16', 2012, 2016), ('trump1_fy17_20', 2017, 2020),
          ('biden_fy21_24', 2021, 2024), ('trump2_fy25_26', 2025, 2026)]
SAMPLES = [('core_15yr_no_covid', 'in_core_15yr_no_covid'), ('fema_only_15yr', 'in_fema_only_15yr'),
           ('usfs_only_15yr', 'in_usfs_only_15yr')]
SIDES = [('pop', 'pop_cd_clean'), ('rcp', 'rcp_cd_clean')]


def adm_of(fy):
    return 'obama_fy12_16' if fy <= 2016 else 'trump1_fy17_20' if fy <= 2020 else 'biden_fy21_24' if fy <= 2024 else 'trump2_fy25_26'


def add_interactions(d):
    d = d.copy()
    d['adm'] = d['fy'].map(adm_of)
    cols = []
    for a, _, _ in ADMINS:
        d['p_' + a] = d['pres_aligned_fy'] * (d['adm'] == a)
        cols.append('p_' + a)
    return d, cols


def pick(res, cols):
    return {c.replace('p_', ''): res['coefs'].get(c) for c in cols}


def safe_ppml(d, y, xs, cl):
    try:
        return m13.run_ppml_hdfe(d, y, xs, 'cd_era_v2', 'fy', cl)
    except Exception as e:  # singular / non-convergence
        return {'error': str(e), 'coefs': {}}


def main():
    aw = pd.read_parquet(OUT / 'master_awards_fy2012_fy2026_v2.parquet')
    panel = m13.build_panel()
    res = {}

    # ---------- 1. Administration-specific district-FE estimates ----------
    adm = {}
    for sname, col in SAMPLES:
        adm[sname] = {}
        for side, cd in SIDES:
            d = m13.merge_awards(panel, aw[aw[col] == 1], cd)
            di, cols = add_interactions(d)
            e = {}
            # pooled reference
            e['pooled_log'] = m13.run_twfe(d, 'log_dol', X_BASE, 'cd_era_v2', 'fy', 'cd_era_v2')['coefs']['pres_aligned_fy']
            e['pooled_ppml'] = safe_ppml(d, 'dol_all', X_BASE, 'cd_era_v2')['coefs'].get('pres_aligned_fy')
            # district-FE interactions, log dollars
            r_log = m13.run_twfe(di, 'log_dol', cols + X_BASE[1:], 'cd_era_v2', 'fy', 'cd_era_v2')
            r_log_st = m13.run_twfe(di, 'log_dol', cols + X_BASE[1:], 'cd_era_v2', 'fy', 'state')
            e['distfe_log_dist_cl'] = pick(r_log, cols)
            e['distfe_log_state_cl'] = pick(r_log_st, cols)
            e['distfe_log_n'] = r_log['n_obs']
            # extensive margin
            r_any = m13.run_twfe(di, 'any_award', cols + X_BASE[1:], 'cd_era_v2', 'fy', 'cd_era_v2')
            e['distfe_any_dist_cl'] = pick(r_any, cols)
            # PPML interactions
            r_p = safe_ppml(di, 'dol_all', cols + X_BASE[1:], 'cd_era_v2')
            r_p_st = safe_ppml(di, 'dol_all', cols + X_BASE[1:], 'state')
            e['distfe_ppml_dist_cl'] = pick(r_p, cols)
            e['distfe_ppml_state_cl'] = pick(r_p_st, cols)
            # PPML winsorize / trim top 1% of district-year dollars (threshold from the estimation sample)
            p99 = float(d['dol_all'].quantile(0.99))
            e['p99_musd'] = round(p99 / 1e6, 2)
            w = di.copy(); w['dol_w'] = w['dol_all'].clip(upper=p99)
            e['distfe_ppml_winsor99'] = pick(safe_ppml(w, 'dol_w', cols + X_BASE[1:], 'cd_era_v2'), cols)
            t = di[di['dol_all'] <= p99].copy()
            e['distfe_ppml_trim99'] = pick(safe_ppml(t, 'dol_all', cols + X_BASE[1:], 'cd_era_v2'), cols)
            # log dollars with winsorized dollars
            w['log_w'] = np.log1p(w['dol_w'].clip(lower=0))
            e['distfe_log_winsor99'] = pick(m13.run_twfe(w, 'log_w', cols + X_BASE[1:], 'cd_era_v2', 'fy', 'cd_era_v2'), cols)
            # within-administration State + FY FE (cross-sectional within states)
            x_adm = [c for c in X_BASE if c != 'house_maj_aligned']
            st = {}
            for a, y0, y1 in ADMINS:
                sub = d[(d['fy'] >= y0) & (d['fy'] <= y1)]
                st[a] = m13.run_twfe(sub, 'log_dol', x_adm, 'state', 'fy', 'state', drop_singletons=False)['coefs'].get('pres_aligned_fy')
            e['statefe_within_admin_log'] = st
            # within-district alignment variation inside each administration
            var = {}
            for a, y0, y1 in ADMINS:
                sub = d[(d['fy'] >= y0) & (d['fy'] <= y1)]
                v = sub.groupby('cd_era_v2')['pres_aligned_fy'].nunique()
                var[a] = int((v > 1).sum())
            e['district_era_units_with_within_admin_variation'] = var
            adm[sname][side] = e
    res['administration_district_fe'] = adm
    print('Done administration splits', flush=True)

    # ---------- 2. Switching estimator ----------
    sw = {}
    for sname, col in SAMPLES:
        sw[sname] = {}
        for side, cd in SIDES:
            d = m13.merge_awards(panel, aw[aw[col] == 1], cd).sort_values(['cd_era_v2', 'fy'])
            full = m13.compute_did_m(d, 'log_dol', 'pres_aligned_fy', n_boot=200)
            dd = d[['cd_era_v2', 'fy', 'log_dol', 'pres_aligned_fy']].dropna().copy()
            dd['y_lag'] = dd.groupby('cd_era_v2')['log_dol'].shift(1)
            dd['tr_lag'] = dd.groupby('cd_era_v2')['pres_aligned_fy'].shift(1)
            dd['fy_lag'] = dd.groupby('cd_era_v2')['fy'].shift(1)
            dd = dd[(dd['fy_lag'] == dd['fy'] - 1)].dropna(subset=['y_lag', 'tr_lag'])
            cells = {}
            for fy, g in dd.groupby('fy'):
                cells[int(fy)] = {
                    'switch_in': int(((g.tr_lag == 0) & (g.pres_aligned_fy == 1)).sum()),
                    'stay_unaligned': int(((g.tr_lag == 0) & (g.pres_aligned_fy == 0)).sum()),
                    'switch_out': int(((g.tr_lag == 1) & (g.pres_aligned_fy == 0)).sum()),
                    'stay_aligned': int(((g.tr_lag == 1) & (g.pres_aligned_fy == 1)).sum()),
                }
            nw = dd[~dd['fy'].isin([2017, 2021, 2025])]
            sw[sname][side] = {
                'unrestricted': full,
                'restricted_non_transition': restricted_did_m(nw),
                'switcher_cells_by_fy': cells,
            }
    res['switching_estimator'] = sw
    print('Done switching estimator', flush=True)

    # ---------- 3. Forest Service PSC F003 split ----------
    us = aw[aw['in_usfs_only_15yr'] == 1].copy()
    us['f003'] = us['product_or_service_code'].astype(str).str.upper().eq('F003')
    us['wf'] = us['def_primary_v2'] == 'wildfire_only'
    fs = {}

    def desc(sub):
        return {'n_awards': int(len(sub)), 'dollars_B': round(float(sub['award_amount'].sum() / 1e9), 3)}

    fs['counts'] = {
        'usfs_all': desc(us),
        'f003': desc(us[us.f003]),
        'non_f003': desc(us[~us.f003]),
        'wildfire_def': desc(us[us.wf]),
        'not_wildfire_def': desc(us[~us.wf]),
        'not_wildfire_def_and_f003': desc(us[(~us.wf) & us.f003]),
        'f003_share_of_not_wildfire_def_awards_pct': round(float(us[(~us.wf) & us.f003].shape[0] / us[~us.wf].shape[0] * 100), 2),
        'f003_share_of_not_wildfire_def_dollars_pct': round(float(us[(~us.wf) & us.f003]['award_amount'].sum() / us[~us.wf]['award_amount'].sum() * 100), 2),
        'wildfire_def_by_fy': {int(k): int(v) for k, v in us[us.wf].groupby('fy').size().items()},
        'f003_by_fy': {int(k): int(v) for k, v in us[us.f003].groupby('fy').size().items()},
    }

    def est(sub, years=None, side='rcp_cd_clean'):
        d = m13.merge_awards(panel, sub, side)
        if years:
            d = d[(d['fy'] >= years[0]) & (d['fy'] <= years[1])]
        lg = m13.run_twfe(d, 'log_dol', X_BASE, 'cd_era_v2', 'fy', 'cd_era_v2')
        an = m13.run_twfe(d, 'any_award', X_BASE, 'cd_era_v2', 'fy', 'cd_era_v2')
        pp = safe_ppml(d, 'dol_all', X_BASE, 'cd_era_v2')
        st = m13.run_twfe(d, 'log_dol', X_BASE, 'cd_era_v2', 'fy', 'state')
        return {'log': lg['coefs']['pres_aligned_fy'], 'log_state_cl': st['coefs']['pres_aligned_fy'],
                'any': an['coefs']['pres_aligned_fy'], 'ppml': pp['coefs'].get('pres_aligned_fy'),
                'n_obs': lg['n_obs'], 'n_awards': int(len(sub))}

    fs['recipient'] = {
        'usfs_all': est(us),
        'f003': est(us[us.f003]),
        'non_f003': est(us[~us.f003]),
        'wildfire_def': est(us[us.wf]),
        'not_wildfire_def': est(us[~us.wf]),
        'fy2021_26_wildfire_def': est(us[us.wf], (2021, 2026)),
        'fy2021_26_not_wildfire_def': est(us[~us.wf], (2021, 2026)),
        'fy2021_26_f003': est(us[us.f003], (2021, 2026)),
        'fy2021_26_non_f003': est(us[~us.f003], (2021, 2026)),
        'fy2012_20_f003': est(us[us.f003], (2012, 2020)),
        'fy2012_20_non_f003': est(us[~us.f003], (2012, 2020)),
        'fy2012_20_all': est(us, (2012, 2020)),
        'fy2021_26_all': est(us, (2021, 2026)),
    }
    fs['place_of_performance'] = {
        'usfs_all': est(us, side='pop_cd_clean'),
        'f003': est(us[us.f003], side='pop_cd_clean'),
        'non_f003': est(us[~us.f003], side='pop_cd_clean'),
    }
    # vendor concentration within F003 vs non-F003
    def conc(frame):
        v = frame.groupby('recipient_uei')['award_amount'].sum().sort_values(ascending=False)
        sh = v / v.sum()
        return {'n_vendors': int(len(v)), 'top10_share_pct': round(float(sh.head(10).sum() * 100), 2),
                'hhi': round(float((sh ** 2).sum() * 10000), 1)}
    fs['vendor_concentration'] = {'f003': conc(us[us.f003]), 'non_f003': conc(us[~us.f003]), 'usfs_all': conc(us)}
    res['usfs_psc_f003_split'] = fs
    print('Done USFS split', flush=True)

    # ---------- 4. Bad-control sensitivity ----------
    bc = {}
    for sname, col in SAMPLES:
        bc[sname] = {}
        for side, cd in SIDES:
            d = m13.merge_awards(panel, aw[aw[col] == 1], cd)
            e = {}
            for lab, xs in [('with_fema_controls', X_BASE), ('without_fema_controls', X_NOFEMA)]:
                lg = m13.run_twfe(d, 'log_dol', xs, 'cd_era_v2', 'fy', 'cd_era_v2')
                lg_st = m13.run_twfe(d, 'log_dol', xs, 'cd_era_v2', 'fy', 'state')
                pp = safe_ppml(d, 'dol_all', xs, 'cd_era_v2')
                p99 = float(d['dol_all'].quantile(0.99))
                w = d.copy(); w['dol_w'] = w['dol_all'].clip(upper=p99)
                pw = safe_ppml(w, 'dol_w', xs, 'cd_era_v2')
                t = d[d['dol_all'] <= p99]
                pt = safe_ppml(t, 'dol_all', xs, 'cd_era_v2')
                e[lab] = {
                    'log': lg['coefs']['pres_aligned_fy'],
                    'log_state_cl_p': lg_st['coefs']['pres_aligned_fy']['p'],
                    'ppml': pp['coefs'].get('pres_aligned_fy'),
                    'ppml_winsor99': pw['coefs'].get('pres_aligned_fy'),
                    'ppml_trim99': pt['coefs'].get('pres_aligned_fy'),
                    'p99_musd': round(p99 / 1e6, 2),
                }
            bc[sname][side] = e
    res['bad_control_sensitivity'] = bc
    print('Done bad-control checks', flush=True)

    # ---------- 5. Awards above $25 million ----------
    def rd(p):
        with zipfile.ZipFile(p) as zf:
            return pd.read_csv(zf.open(zf.namelist()[0]), low_memory=False)
    src = BASE / 'data' / 'usaspending_above25m'
    parts = []
    for name, flag in [('above_fema_usfs', 'src_fema_usfs'), ('above_def_fy12_21', 'src_def'), ('above_def_fy22_26', 'src_def')]:
        d = rd(src / f'{name}.zip')
        d[flag] = 1
        parts.append(d)
    allu = pd.concat(parts, ignore_index=True)
    allu['src_fema_usfs'] = allu['src_fema_usfs'].fillna(0)
    allu['src_def'] = allu['src_def'].fillna(0)
    agg = allu.groupby('contract_award_unique_key').agg(src_fema_usfs=('src_fema_usfs', 'max'), src_def=('src_def', 'max')).reset_index()
    allu = allu.drop(columns=['src_fema_usfs', 'src_def']).drop_duplicates('contract_award_unique_key').merge(agg, on='contract_award_unique_key')
    allu['amt'] = pd.to_numeric(allu['total_obligated_amount'])
    codes = allu['disaster_emergency_fund_codes'].map(m13_parse)
    allu['def_primary'] = codes.map(classify_def)
    allu['has_covid'] = codes.map(lambda s: int(bool(s & COVID)))
    allu['has_iija'] = codes.map(lambda s: int(bool(s & IIJA)))
    allu['has_ukr'] = codes.map(lambda s: int(bool(s & UKR)))
    nia = allu['national_interest_action_code'].fillna('').astype(str).str.strip().str.upper() if 'national_interest_action_code' in allu.columns else pd.Series('', index=allu.index)
    core = (
        ((allu['src_fema_usfs'] == 1)
         | allu['def_primary'].isin(['disaster_or_other_emergency_only', 'wildfire_only'])
         | ((allu['def_primary'] == 'mixed') & (allu['has_covid'] == 0) & (allu['has_iija'] == 0) & (allu['has_ukr'] == 0)))
        & (allu['has_covid'] == 0)
        & (~allu['def_primary'].isin(['covid_only', 'iija_only', 'ukraine_only']))
    )
    allu['core'] = core.astype(int)
    win = allu[(allu.amt >= 25e4) & (allu.amt <= 25e6)]
    above = allu[allu.amt > 25e6]
    mk = set(aw['contract_award_unique_key'])
    top = {
        'uncapped_union_awards': int(len(allu)),
        'window_awards_in_uncapped_pull': int(len(win)),
        'master_panel_awards': int(len(aw)),
        'window_keys_matching_master': int(len(set(win['contract_award_unique_key']) & mk)),
        'above_25m_awards': int(len(above)),
        'above_25m_dollars_B': round(float(above.amt.sum() / 1e9), 2),
        'window_dollars_B': round(float(win.amt.sum() / 1e9), 2),
        'above_25m_share_of_awards_pct': round(float(len(above) / (len(above) + len(win)) * 100), 2),
        'above_25m_share_of_dollars_pct': round(float(above.amt.sum() / (above.amt.sum() + win.amt.sum()) * 100), 2),
        'above_25m_median_musd': round(float(above.amt.median() / 1e6), 2),
        'above_25m_max_B': round(float(above.amt.max() / 1e9), 2),
        'above_25m_by_fy': {int(k): {'n': int(v['count']), 'dollars_B': round(float(v['sum'] / 1e9), 2)} for k, v in above.groupby('award_base_action_date_fiscal_year')['amt'].agg(['count', 'sum']).iterrows()},
        'above_25m_top_agencies': {str(k): int(v) for k, v in above['awarding_sub_agency_name'].value_counts().head(8).items()},
    }
    for lab, mask_col in [('core', 'core'), ('fema_usfs', 'src_fema_usfs')]:
        a_ = above[above[mask_col] == 1]; w_ = win[win[mask_col] == 1]
        top[f'{lab}_above_25m_awards'] = int(len(a_))
        top[f'{lab}_above_25m_dollars_B'] = round(float(a_.amt.sum() / 1e9), 2)
        top[f'{lab}_window_awards'] = int(len(w_))
        top[f'{lab}_window_dollars_B'] = round(float(w_.amt.sum() / 1e9), 2)
        top[f'{lab}_above_25m_share_of_awards_pct'] = round(float(len(a_) / (len(a_) + len(w_)) * 100), 2)
        top[f'{lab}_above_25m_share_of_dollars_pct'] = round(float(a_.amt.sum() / (a_.amt.sum() + w_.amt.sum()) * 100), 2)
    res['above_25m_exclusion'] = top
    print('Done above-$25M audit', flush=True)

    (OUT / '16_administration_and_sensitivity_checks.json').write_text(json.dumps(res, indent=2, default=float))
    print('Wrote outputs/16_administration_and_sensitivity_checks.json')


COVID = {"L", "M", "N", "O", "P", "U", "V"}
IIJA = {"Z"}
UKR = {"6", "AAA", "AAJ"}
WILD = {"5", "T", "AAC", "AAM"}
IGNORED = {"9", "Q", "QQQ", "1", ""}


def m13_parse(val):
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


def restricted_did_m(d, n_boot=200, seed=42):
    import scipy.stats as stats
    d = d.copy()
    d['dy'] = d['log_dol'] - d['y_lag']

    def _est(fr):
        npl = dpl = nmi = dmi = 0.0
        for fy, g in fr.groupby('fy'):
            si = g[(g.tr_lag == 0) & (g.pres_aligned_fy == 1)]; s0 = g[(g.tr_lag == 0) & (g.pres_aligned_fy == 0)]
            if len(si) > 0 and len(s0) > 0:
                npl += len(si) * (si.dy.mean() - s0.dy.mean()); dpl += len(si)
            so = g[(g.tr_lag == 1) & (g.pres_aligned_fy == 0)]; s1 = g[(g.tr_lag == 1) & (g.pres_aligned_fy == 1)]
            if len(so) > 0 and len(s1) > 0:
                nmi += len(so) * (s1.dy.mean() - so.dy.mean()); dmi += len(so)
        tot = dpl + dmi
        return ((npl + nmi) / tot if tot > 0 else np.nan), int(dpl), int(dmi)

    b0, nin, nout = _est(d)
    rng = np.random.default_rng(seed)
    ents = d['cd_era_v2'].unique(); grps = {k: v for k, v in d.groupby('cd_era_v2')}
    bs = [_est(pd.concat([grps[e] for e in rng.choice(ents, len(ents), replace=True)], ignore_index=True))[0] for _ in range(n_boot)]
    bs = np.array([x for x in bs if np.isfinite(x)])
    se = float(np.std(bs, ddof=1))
    p = float(2 * (1 - stats.norm.cdf(abs(b0 / se)))) if se > 0 else np.nan
    return {'did_m': round(float(b0), 4), 'se_boot': round(se, 4), 'p': round(p, 4),
            'ci95': [round(b0 - 1.96 * se, 4), round(b0 + 1.96 * se, 4)], 'n_switch_in': nin, 'n_switch_out': nout}


if __name__ == '__main__':
    main()
