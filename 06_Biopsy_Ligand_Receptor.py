import os
import re
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
FIG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

def get_patient_id(s):
    s = str(s)
    num = re.findall(r'\d+', s)[0]
    if s.startswith('LUNG_'): return "P00" + num
    elif s.startswith(('EBUS_', 'BRONCHO_', 'EFFUSION_')): return "P10" + num
    elif s.startswith('LN_'): return "P20" + num
    return "P30" + num

def main():
    rng = np.random.default_rng(42)
    print("--- SCRIPT 06: MALIGNANT-TO-IMMUNE-SUBTYPE CO-EXPRESSION (PATIENT-CLUSTERED BOOTSTRAP) ---")
    ad_d = sc.read_h5ad(os.path.join(DATA_DIR, 'GSE131907_FINAL_ANNOTATED.h5ad'))
    raw_d = ad_d.raw.to_adata()
    raw_d.obs = ad_d.obs.copy()
    raw_d.obs['Patient_ID'] = raw_d.obs['Sample'].apply(get_patient_id)

    sub_lr = raw_d[raw_d.obs['Sample_Origin'].isin(['tLung', 'tL/B', 'mLN'])].copy()
    lr_specs = [
        ('MIF', 'CD74', 'Myeloid cells'), ('SPP1', 'CD44', 'Myeloid cells'),
        ('SPP1', 'CD44', 'T lymphocytes'), ('LGALS9', 'HAVCR2', 'Myeloid cells'),
        ('LGALS9', 'HAVCR2', 'NK cells'), ('TGFB1', 'TGFBR2', 'Myeloid cells'),
        ('THBS1', 'CD47', 'Myeloid cells'), ('CD274', 'PDCD1', 'T lymphocytes')
    ]
    g_lr = list({x[0] for x in lr_specs} | {x[1] for x in lr_specs})
    mat_lr = pd.DataFrame(sub_lr[:, g_lr].X.toarray() if hasattr(sub_lr[:, g_lr].X, 'toarray') else sub_lr[:, g_lr].X, columns=g_lr)
    mat_lr['Sample'] = sub_lr.obs['Sample'].values
    mat_lr['Patient'] = sub_lr.obs['Patient_ID'].values
    mat_lr['Origin'] = sub_lr.obs['Sample_Origin'].values
    mat_lr['CT'] = sub_lr.obs['Cell_type'].astype(str).values
    mat_lr['Is_Mal'] = sub_lr.obs['Cell_subtype'].isin({'tS1', 'tS2', 'tS3', 'Malignant cells'}).values

    lr_rows = []
    alpha_sim = 0.05 / len(lr_specs)
    for lig, rec, imm_t in lr_specs:
        ml = mat_lr[mat_lr['Is_Mal']].groupby(['Sample', 'Patient', 'Origin'])[lig].mean()
        ir = mat_lr[mat_lr['CT'] == imm_t].groupby(['Sample', 'Patient', 'Origin'])[rec].mean()
        cb = pd.concat([ml.rename('L'), ir.rename('R')], axis=1).dropna().reset_index()
        cb['Prod'] = cb['L'] * cb['R']
        cb['Z'] = (cb['Prod'] - cb['Prod'].mean()) / (cb['Prod'].std() or 1.0)
        cb['Is_Met'] = (cb['Origin'] == 'mLN').astype(int)

        pats_lr = cb['Patient'].unique()
        b_diffs = []
        for _ in range(2000):
            sp_p = rng.choice(pats_lr, size=len(pats_lr), replace=True)
            sb = pd.concat([cb[cb['Patient'] == p] for p in sp_p], ignore_index=True)
            if sb['Is_Met'].nunique() == 2:
                b_diffs.append(sb[sb['Is_Met']==1]['Z'].mean() - sb[sb['Is_Met']==0]['Z'].mean())
        ci_l, ci_h = np.percentile(b_diffs, [100*(alpha_sim/2), 100*(1 - alpha_sim/2)])
        _, p_ov = mannwhitneyu(cb[cb['Is_Met']==1]['Z'], cb[cb['Is_Met']==0]['Z'])
        _, p_eb = mannwhitneyu(cb[cb['Origin']=='mLN']['Z'], cb[cb['Origin']=='tL/B']['Z'])
        lr_rows.append({
            'Axis': f"Mal({lig}) -> {imm_t.split()[0]}({rec})",
            'tLung_Mean': cb[cb['Origin']=='tLung']['Prod'].mean(),
            'tLB_Mean': cb[cb['Origin']=='tL/B']['Prod'].mean(),
            'mLN_Mean': cb[cb['Origin']=='mLN']['Prod'].mean(),
            'SMD_mLN_vs_Primary': cb[cb['Is_Met']==1]['Z'].mean() - cb[cb['Is_Met']==0]['Z'].mean(),
            'PatientCluster_Sim95CI_Low': ci_l, 'PatientCluster_Sim95CI_High': ci_h,
            'Nominal_P_Overall': p_ov, 'EBUS_Matched_P_mLN_vs_tLB': p_eb
        })
    lr_df = pd.DataFrame(lr_rows)
    lr_df['BH_FDR_Q_Overall'] = multipletests(lr_df['Nominal_P_Overall'], method='fdr_bh')[1]
    lr_df.to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_7.csv'), index=False)

    fig4, ax4 = plt.subplots(figsize=(9.6, 5.2))
    lr_plot = lr_df.iloc[::-1].reset_index(drop=True)
    y4, xs4 = np.arange(len(lr_plot)), lr_plot['SMD_mLN_vs_Primary'].values
    ax4.errorbar(xs4, y4, xerr=[np.maximum(0, xs4 - lr_plot['PatientCluster_Sim95CI_Low'].values),
                                np.maximum(0, lr_plot['PatientCluster_Sim95CI_High'].values - xs4)],
                 fmt='o', color='#1D3557', ecolor='#1D3557', elinewidth=1.8, capsize=4, markersize=7.5)
    for yi, r in lr_plot.iterrows():
        ax4.text(r['SMD_mLN_vs_Primary'], yi + 0.18, f"p={r['Nominal_P_Overall']:.3f} (EBUS p={r['EBUS_Matched_P_mLN_vs_tLB']:.2f})",
                 fontsize=8.8, ha='center', color='#333333')
    ax4.axvline(0, color='black', ls='--', lw=1.1)
    ax4.set_yticks(y4); ax4.set_yticklabels(lr_plot['Axis'], fontsize=10.5, fontweight='medium')
    ax4.set_xlabel('Standardized Mean Difference (mLN - Primary Malignant Biopsies)\nwith Patient-Clustered Simultaneous 95% Bootstrap CIs', fontweight='bold')
    sns.despine(ax=ax4)
    fig4.tight_layout()
    fig4.savefig(os.path.join(FIG_DIR, 'Figure_4_BiopsyLevel_LR_Coexpression.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig4)
    print("--- SCRIPT 06 COMPLETE ---")

if __name__ == "__main__":
    main()
