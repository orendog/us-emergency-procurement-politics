#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parents[1] / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})

# FIGURE 1: Two-Panel Coefficient & TOST Equivalence-Bound Forest Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0), gridspec_kw={'width_ratios': [1, 1.15]})

labels_a = [
    'Core 15-Yr PoP: Strict Noncomp.',
    'Core 15-Yr PoP: Broad Discretion',
    'Core 15-Yr Recip.: Strict Noncomp.',
    'Core 15-Yr Recip.: Broad Discretion',
    'IDV/BPA Orders PoP: Strict Noncomp.',
    'Standalone Contracts PoP: Strict',
    'Local-Area Set-Aside (FEMA PoP)',
    'Local-Area Set-Aside (Stafford Only)',
]
est_a = [(-0.13,0.57),(-0.06,0.68),(0.20,0.61),(0.04,0.75),(-0.33,0.41),(-0.19,1.43),(0.13,0.79),(2.67,1.83)]
y_a = np.arange(len(labels_a))[::-1]
ax1.axvspan(-2.0, 2.0, color='#dbeafe', alpha=0.65, zorder=0, label='TOST ±2 pp Equivalence Zone')
ax1.axvline(0, color='#334155', lw=1.1, ls='-', zorder=1)
for yi, (b, se) in zip(y_a, est_a):
    ci = 1.96 * se
    col = '#1d4ed8' if abs(b) + ci <= 2.05 else '#475569'
    ax1.errorbar(b, yi, xerr=ci, fmt='o', color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6, zorder=3)
ax1.set_yticks(y_a); ax1.set_yticklabels(labels_a, fontsize=9.2)
ax1.set_xlabel('Presidential Alignment Effect (Percentage Points, 95% CI)', fontsize=9.5)
ax1.set_title('A. Award-Level Discretion & Set-Asides\n(Tightly Bounded ±2 pp Null)', fontsize=10.8, fontweight='bold', pad=10)
ax1.set_xlim(-4.2, 6.8)
ax1.legend(loc='upper right', frameon=True, fontsize=8.5, facecolor='white', framealpha=0.95)

labels_b = [
    'Core 15-Yr PoP (Log $)',
    'Core 15-Yr PoP (District-FE PPML)',
    'Core 15-Yr Recip. (District-FE PPML)',
    'FEMA-Only PoP (District-FE PPML)',
    'FEMA-Only Recip. (Winsor. PPML)',
    'FEMA-Only Recip. (Log $)',
    'USFS Fire Suppression (PSC F003) Recip. (Log $)',
    'USFS Non-Fire-Suppression Recip. (Log $)',
    'U.S. Senate Co-Partisan: Core PoP',
    'U.S. Senate Co-Partisan: FEMA PoP',
]
est_b = [(0.079,0.170),(0.037,0.048),(0.042,0.042),(0.143,0.091),(0.111,0.068),(0.067,0.148),(-0.022,0.083),(0.487,0.142),(0.991,0.377),(0.116,0.341)]
y_b = np.arange(len(labels_b))[::-1]
ax2.axvspan(-0.50, 0.50, color='#dcfce7', alpha=0.65, zorder=0, label='TOST ±0.50 Log-Pt Equivalence Zone')
ax2.axvline(0, color='#334155', lw=1.1, ls='-', zorder=1)
for idx, (yi, (b, se)) in enumerate(zip(y_b, est_b)):
    ci = 1.96 * se
    is_exc = idx in (7, 8)
    col = '#b91c1c' if is_exc else '#047857'
    ax2.errorbar(b, yi, xerr=ci, fmt=('s' if is_exc else 'o'), color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6, zorder=3)
ax2.set_yticks(y_b); ax2.set_yticklabels(labels_b, fontsize=9.2)
ax2.set_xlabel('Effect Size (Log Points / PPML Log-Ratio, 95% CI)', fontsize=9.5)
ax2.set_title('B. District-FE Dollar Flows: Insulation vs. Exceptions\n(Red Squares = Routine USFS & Non-FEMA Senate)', fontsize=10.8, fontweight='bold', pad=10)
ax2.set_xlim(-0.75, 1.85)
ax2.legend(loc='upper right', frameon=True, fontsize=8.5, facecolor='white', framealpha=0.95)

fig.tight_layout(w_pad=2.5)
fig.savefig(FIG_DIR / 'fig1_equivalence_forest.png', dpi=220, bbox_inches='tight')
plt.close(fig)

# FIGURE 2: Contiguous County-Border Disaster Jump (PoP vs. Recipient Timing)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
windows = ['Same FY\n(t)', 'Next FY\n(t+1)', 'Combined 2-Yr\n(t + t+1)', 'Clean Neighbor\n(t, no t-1 DR)']
x = np.arange(len(windows)); off = 0.16
core_pop_b, core_pop_se = [0.278, 0.148, 0.280, 0.293], [0.103, 0.106, 0.127, 0.110]
core_rcp_b, core_rcp_se = [0.042, 0.082, 0.034, np.nan], [0.109, 0.108, 0.127, np.nan]
fema_pop_b, fema_pop_se = [0.139, 0.103, 0.192, 0.122], [0.064, 0.060, 0.083, 0.063]
fema_rcp_b, fema_rcp_se = [0.075, 0.090, 0.068, np.nan], [0.065, 0.065, 0.083, np.nan]
for ax, title, pb, pse, rb, rse in [
    (ax1, 'A. Core 15-Year Non-COVID Panel', core_pop_b, core_pop_se, core_rcp_b, core_rcp_se),
    (ax2, 'B. FEMA-Only 15-Year Panel', fema_pop_b, fema_pop_se, fema_rcp_b, fema_rcp_se),
]:
    ax.axhline(0, color='#334155', lw=1.1, ls='-')
    ax.errorbar(x - off, pb, yerr=1.96*np.array(pse), fmt='o', color='#1d4ed8', ecolor='#1d4ed8', elinewidth=2.0, capsize=4, markersize=7, label='Place of Performance (Work Location)')
    valid = ~np.isnan(rb)
    ax.errorbar(x[valid] + off, np.array(rb)[valid], yerr=1.96*np.array(rse)[valid], fmt='s', color='#dc2626', ecolor='#dc2626', elinewidth=2.0, capsize=4, markersize=7, label='Recipient Headquarters (Vendor Location)')
    ax.set_xticks(x); ax.set_xticklabels(windows, fontsize=9.2)
    ax.set_title(title, fontsize=10.8, fontweight='bold', pad=10)
    ax.set_ylim(-0.28, 0.62)
ax1.set_ylabel('Disaster-Border Jump in Log(1 + Dollars)\n(Pair × FY FE, Two-Way Clustered 95% CI)', fontsize=9.5)
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=True, fontsize=9.2, facecolor='white')
fig.suptitle('Geographic Vendor Leakage Across 18,730 Discordant Contiguous County Pairs (FY2012–FY2026)', fontsize=11.5, fontweight='bold', y=1.03)
fig.tight_layout(rect=[0, 0, 1, 0.89])
fig.savefig(FIG_DIR / 'fig2_county_border_timing.png', dpi=220, bbox_inches='tight')
plt.close(fig)
print('Regenerated both figures cleanly')
