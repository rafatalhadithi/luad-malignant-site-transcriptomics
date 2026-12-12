import os
import pandas as pd
import numpy as np
import scanpy as sc
import gseapy as gp
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
FIG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

def ols_dge_gsea(X_mat, gene_list, Y_mat, clusters=None):
    N_obs, k_p = X_mat.shape
    XtX_inv = np.linalg.inv(X_mat.T @ X_mat)
    beta = XtX_inv @ (X_mat.T @ Y_mat)
    resid = Y_mat - X_mat @ beta
    if clusters is None:
        dof = N_obs - k_p
        mse = (resid ** 2).sum(axis=0) / dof
        se = np.sqrt(np.maximum(mse * XtX_inv[1, 1], 1e-12))
    else:
        u_cl = np.unique(clusters)
        G = len(u_cl)
        dof = G - 1
        scale_cr1 = (G / (G - 1.0)) * ((N_obs - 1.0) / (N_obs - k_p))
        w_i = X_mat @ XtX_inv[1, :]
        cl_scores = np.zeros((G, Y_mat.shape[1]))
        for gi, cl_id in enumerate(u_cl):
            m_cl = (clusters == cl_id)
            cl_scores[gi, :] = (w_i[m_cl, None] * resid[m_cl, :]).sum(axis=0)
        se = np.sqrt(np.maximum(scale_cr1 * (cl_scores ** 2).sum(axis=0), 1e-12))

    t_st = beta[1, :] / se
    p_vl = 2.0 * t_dist.sf(np.abs(t_st), df=dof)
    q_vl = multipletests(p_vl, method='fdr_bh')[1]
    dge_tab = pd.DataFrame({'Gene': gene_list, 'Beta_Log2CPM': beta[1, :], 'T_Stat': t_st, 'P_Value': p_vl, 'BH_FDR_Q': q_vl})
    rnk = dge_tab[['Gene', 'T_Stat']].dropna().sort_values('T_Stat', ascending=False)
    gs = gp.prerank(rnk=rnk, gene_sets='MSigDB_Hallmark_2020', threads=4, min_size=5, max_size=500, permutation_num=1000, seed=42).res2d.copy()
    gs['Clean_Term'] = (gs['Term'].astype(str).str.replace('Hallmark ', '', regex=False)
                        .str.replace('_', ' ', regex=False).str.replace('  ', ' ', regex=False)
                        .str.replace('Pperoxisome', 'Peroxisome', regex=False).str.replace('heme Metabolism', 'Heme Metabolism', regex=False))
    for c in ['NES', 'NOM p-val', 'FDR q-val']:
        gs[c] = pd.to_numeric(gs[c], errors='coerce')
    return dge_tab, gs

def main():
    print("--- SCRIPT 04: MALIGNANT PSEUDO-BULK OLS DGE & PATIENT-CLUSTERED COVARIATE GSEA ---")
    ad_d = sc.read_h5ad(os.path.join(DATA_DIR, 'GSE131907_FINAL_ANNOTATED.h5ad'))
    raw_d = ad_d.raw.to_adata()
    raw_d.obs = ad_d.obs.copy()

    mal_d = raw_d[(raw_d.obs['Cell_subtype'].isin({'tS1', 'tS2', 'tS3', 'Malignant cells'})) &
                  (raw_d.obs['Sample_Origin'].isin(['tLung', 'tL/B', 'mLN']))].copy()
    mal_d.obs['Is_Met'] = np.where(mal_d.obs['Sample_Origin'] == 'mLN', 1, 0)
    mal_d.obs['Is_EBUS'] = np.where(mal_d.obs['Sample_Origin'].isin(['tL/B', 'mLN']), 1, 0)

    pb_d_rows, md_d_rows = [], []
    for s in mal_d.obs['Sample'].unique():
        idx = (mal_d.obs['Sample'] == s).values
        lin = np.asarray(np.expm1(mal_d.X[idx]).sum(axis=0)).flatten()
        pb_d_rows.append(np.log2((lin / lin.sum()) * 1e6 + 1.0))
        r0 = mal_d.obs.iloc[np.where(idx)[0][0]]
        md_d_rows.append({'Sample': s, 'Is_Met': int(r0['Is_Met']), 'Is_EBUS': int(r0['Is_EBUS']), 'Log_N': np.log10(idx.sum())})
    pb_d = pd.DataFrame(pb_d_rows, columns=mal_d.var_names)
    md_d = pd.DataFrame(md_d_rows)
    keep_d = pb_d.columns[(pb_d > 0.5).mean(axis=0) >= 0.25].tolist()

    dge_ov, gs_ov = ols_dge_gsea(sm.add_constant(md_d[['Is_Met', 'Log_N']].values), keep_d, pb_d[keep_d].values)
    dge_eb, gs_eb = ols_dge_gsea(sm.add_constant(md_d[['Is_Met', 'Is_EBUS', 'Log_N']].values), keep_d, pb_d[keep_d].values)

    pd.merge(dge_ov, dge_eb, on='Gene', suffixes=('_Overall_AdjCellCount', '_EBUSMatched_AdjModality')).sort_values(
        'P_Value_Overall_AdjCellCount').to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_1.csv'), index=False)

    gs_d_both = pd.merge(gs_ov[['Clean_Term', 'NES', 'NOM p-val', 'FDR q-val']],
                         gs_eb[['Clean_Term', 'NES', 'NOM p-val', 'FDR q-val']],
                         on='Clean_Term', suffixes=('_Overall', '_ModalityAdjusted'))
    gs_d_both.to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_2.csv'), index=False)

    ad_m = sc.read_h5ad(os.path.join(DATA_DIR, 'maynard_annotated.h5ad'))
    obs_m = ad_m.obs.copy()
    if ad_m.raw is not None:
        ad_m = ad_m.raw.to_adata()
        ad_m.obs = obs_m
    ad_m.obs['Clean_Patient_ID'] = ad_m.obs['patient_id'].astype(str).str.replace('_NAT', '', regex=False)
    is_nat = (ad_m.obs['patient_id'].astype(str).str.endswith('_NAT') |
              (ad_m.obs['sample_type'].astype(str) == 'NAT') |
              (ad_m.obs['pathlogy_review'].astype(str) == 'normal'))
    mal_m = ad_m[(ad_m.obs['general_annotation'].astype(str).str.lower() == 'epithelial') & (~is_nat) &
                 (~ad_m.obs['main_seurat_cluster'].astype(str).isin({'7', '10', '11', '18', '22'})) &
                 (ad_m.obs['primary_or_metastaic'].isin(['Primary', 'Metastatic']))].copy()
    sc.pp.normalize_total(mal_m, target_sum=1e4)
    sc.pp.log1p(mal_m)

    pb_m_rows, md_m_rows = [], []
    for s in mal_m.obs['sample_name'].unique():
        idx = (mal_m.obs['sample_name'] == s).values
        if idx.sum() < 5: continue
        lin = np.asarray(np.expm1(mal_m.X[idx]).sum(axis=0)).flatten()
        pb_m_rows.append(np.log2((lin / lin.sum()) * 1e6 + 1.0))
        r0 = mal_m.obs.iloc[np.where(idx)[0][0]]
        md_m_rows.append({
            'Patient': r0['Clean_Patient_ID'],
            'Is_Met': 1 if r0['primary_or_metastaic'] == 'Metastatic' else 0,
            'Is_Treated': 0 if 'naive' in str(r0['analysis']).lower() else 1,
            'Is_EGFR': 1 if 'EGFR' in str(r0['driver_gene']).upper() else 0,
            'Log_N': np.log10(idx.sum())
        })
    pb_m = pd.DataFrame(pb_m_rows, columns=mal_m.var_names)
    md_m = pd.DataFrame(md_m_rows)
    keep_m = pb_m.columns[(pb_m > 0.5).mean(axis=0) >= 0.25].tolist()

    _, gs_m = ols_dge_gsea(
        sm.add_constant(md_m[['Is_Met', 'Is_Treated', 'Is_EGFR', 'Log_N']].values),
        keep_m, pb_m[keep_m].values, clusters=md_m['Patient'].values
    )
    gs_m.to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_12.csv'), index=False)

    g3 = pd.merge(gs_d_both, gs_m[['Clean_Term', 'NES', 'NOM p-val', 'FDR q-val']], on='Clean_Term')
    focus = ['Oxidative Phosphorylation', 'Myc Targets V1', 'E2F Targets', 'DNA Repair', 'mTORC1 Signaling',
             'Glycolysis', 'Interferon Alpha Response', 'Interferon Gamma Response', 'Hypoxia', 'Reactive Oxygen Species Pathway']
    sub_g2 = g3[g3['Clean_Term'].isin(focus)].sort_values('NES_Overall', ascending=True)

    fig2, ax2 = plt.subplots(figsize=(11.5, 6.6))
    yp, h = np.arange(len(sub_g2)), 0.26
    ax2.barh(yp + h, sub_g2['NES_Overall'], height=h, color='#1D3557', edgecolor='black', label='Discovery Malignant (mLN vs. tLung+tL/B, adj. cell count)')
    ax2.barh(yp,     sub_g2['NES_ModalityAdjusted'], height=h, color='#457B9D', edgecolor='black', label='Discovery Modality-Matched (EBUS mLN vs. tL/B, adj. cell count)')
    ax2.barh(yp - h, sub_g2['NES'], height=h, color='#D62828', edgecolor='black', label='External Malignant (PRJNA591860, patient-clustered adj. therapy, EGFR & cell count)')
    for i_r, (_, r) in enumerate(sub_g2.iterrows()):
        for off_y, nv, qv in [(h, r['NES_Overall'], r['FDR q-val_Overall']),
                              (0, r['NES_ModalityAdjusted'], r['FDR q-val_ModalityAdjusted']),
                              (-h, r['NES'], r['FDR q-val'])]:
            if qv < 0.05:
                ax2.text(nv + (0.05 if nv >= 0 else -0.05), i_r + off_y, '*',
                         va='center', ha='left' if nv >= 0 else 'right', fontweight='bold', fontsize=12)
    ax2.set_yticks(yp); ax2.set_yticklabels(sub_g2['Clean_Term'], fontsize=11)
    ax2.axvline(0, color='black', lw=1.1); ax2.set_xlim(-0.8, 3.75)
    ax2.set_xlabel('Normalized Enrichment Score (NES) [Metastatic-Site vs. Primary-Site Malignant Cells]', fontweight='bold')
    ax2.legend(loc='lower right', frameon=True, fontsize=9.3)
    sns.despine(ax=ax2)
    fig2.tight_layout()
    fig2.savefig(os.path.join(FIG_DIR, 'Figure_2_CrossCohort_GSEA.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig2)
    print("--- SCRIPT 04 COMPLETE ---")

if __name__ == "__main__":
    main()
