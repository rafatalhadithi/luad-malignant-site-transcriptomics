import os
import re
import pandas as pd
import numpy as np
import scanpy as sc
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score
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
    print("--- SCRIPT 03: PATIENT-GROUPED MALIGNANT CLASSIFIER & SIGNED S10 VALIDATION ---")

    ad_d = sc.read_h5ad(os.path.join(DATA_DIR, 'GSE131907_FINAL_ANNOTATED.h5ad'))
    raw_d = ad_d.raw.to_adata()
    raw_d.obs = ad_d.obs.copy()
    raw_d.obs['Patient_ID'] = raw_d.obs['Sample'].apply(get_patient_id)
    raw_d.obs['Suffix_ID'] = raw_d.obs['Sample'].apply(lambda s: re.findall(r'\d+', str(s))[0])

    mal_d = raw_d[(raw_d.obs['Cell_subtype'].isin({'tS1', 'tS2', 'tS3', 'Malignant cells'})) &
                  (raw_d.obs['Sample_Origin'].isin(['tLung', 'tL/B', 'mLN']))].copy()
    mal_d.obs['Is_Met'] = np.where(mal_d.obs['Sample_Origin'] == 'mLN', 1, 0)

    pb_d_rows, md_d_rows = [], []
    for s in mal_d.obs['Sample'].unique():
        idx = (mal_d.obs['Sample'] == s).values
        lin = np.asarray(np.expm1(mal_d.X[idx]).sum(axis=0)).flatten()
        pb_d_rows.append(np.log2((lin / lin.sum()) * 1e6 + 1.0))
        r0 = mal_d.obs.iloc[np.where(idx)[0][0]]
        md_d_rows.append({'Sample': s, 'Patient_ID': r0['Patient_ID'], 'Suffix_ID': r0['Suffix_ID'],
                          'Origin': r0['Sample_Origin'], 'Is_Met': int(r0['Is_Met'])})
    pb_d_full = pd.DataFrame(pb_d_rows, columns=mal_d.var_names)
    md_d = pd.DataFrame(md_d_rows)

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
            'Sample': s, 'Patient': r0['Clean_Patient_ID'],
            'Is_Met': 1 if r0['primary_or_metastaic'] == 'Metastatic' else 0,
            'Is_Treated': 0 if 'naive' in str(r0['analysis']).lower() else 1,
            'Is_EGFR': 1 if 'EGFR' in str(r0['driver_gene']).upper() else 0,
            'N_Cells': int(idx.sum()), 'Log_N': np.log10(idx.sum())
        })
    pb_m_full = pd.DataFrame(pb_m_rows, columns=mal_m.var_names)
    md_m = pd.DataFrame(md_m_rows)

    tcga_sub = os.path.join(DATA_DIR, 'tcga_luad', 'luad_tcga_pan_can_atlas_2018', 'data_mrna_seq_v2_rsem.txt')
    tcga_alt = os.path.join(DATA_DIR, 'data_mrna_seq_v2_rsem.txt')
    tcga_p = tcga_sub if os.path.exists(tcga_sub) else tcga_alt
    tcga_genes = set(pd.read_csv(tcga_p, sep='\t', usecols=[0]).iloc[:, 0].dropna().astype(str))

    all_shared = [g for g in raw_d.var_names if (g in ad_m.var_names) and (g in tcga_genes)]
    det_frac = np.asarray((mal_d.X > 0).mean(axis=0)).flatten()
    det10_set = set(mal_d.var_names[det_frac >= 0.10])
    cand_hvgs = [g for g in ad_d.var_names[ad_d.var['highly_variable']] if (g in det10_set) and (g in all_shared)]

    R_d_all = pb_d_full[all_shared].rank(axis=1, pct=True)
    R_m_all = pb_m_full[all_shared].rank(axis=1, pct=True)
    y_d = md_d['Is_Met'].values

    cv_rows = []
    for grp_lbl, grp_col in [('Official_Patient_ID (22 Patients)', 'Patient_ID'),
                             ('Conservative_Numeric_Suffix (19 Clusters)', 'Suffix_ID')]:
        gkf = GroupKFold(n_splits=5)
        oof_rf, oof_lr = np.zeros(len(y_d)), np.zeros(len(y_d))
        for tr, te in gkf.split(R_d_all, y_d, groups=md_d[grp_col].values):
            X_tr_cand, y_tr = R_d_all.iloc[tr][cand_hvgs], y_d[tr]
            tv, _ = ttest_ind(X_tr_cand[y_tr == 0], X_tr_cand[y_tr == 1], equal_var=False)
            tk = pd.Series(np.abs(tv), index=cand_hvgs).fillna(0).sort_values(ascending=False).head(10).index.tolist()
            rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42).fit(R_d_all.iloc[tr][tk], y_tr)
            sc_f = StandardScaler().fit(R_d_all.iloc[tr][tk])
            lr = LogisticRegression(class_weight='balanced', random_state=42).fit(sc_f.transform(R_d_all.iloc[tr][tk]), y_tr)
            oof_rf[te] = rf.predict_proba(R_d_all.iloc[te][tk])[:, 1]
            oof_lr[te] = lr.predict_proba(sc_f.transform(R_d_all.iloc[te][tk]))[:, 1]
        cv_rows.append({
            'Grouping_Scheme': grp_lbl,
            'RF_ROC_AUC': roc_auc_score(y_d, oof_rf), 'RF_Accuracy': accuracy_score(y_d, oof_rf >= 0.5), 'RF_Macro_F1': f1_score(y_d, oof_rf >= 0.5, average='macro'),
            'LogReg_ROC_AUC': roc_auc_score(y_d, oof_lr), 'LogReg_Accuracy': accuracy_score(y_d, oof_lr >= 0.5), 'LogReg_Macro_F1': f1_score(y_d, oof_lr >= 0.5, average='macro')
        })
    pd.DataFrame(cv_rows).to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_5.csv'), index=False)

    tv_full, pv_full = ttest_ind(pb_d_full[cand_hvgs][y_d == 0], pb_d_full[cand_hvgs][y_d == 1], equal_var=False)
    feat_tab = pd.DataFrame({
        'Gene': cand_hvgs, 'Welch_T_Primary_vs_mLN': tv_full, 'Nominal_P': pv_full,
        'Abs_T': np.abs(tv_full), 'Sign_Weight_w': np.where(tv_full > 0, 1, -1),
        'Mean_Log2CPM_tLung': [pb_d_full.loc[md_d['Origin']=='tLung', g].mean() for g in cand_hvgs],
        'Mean_Log2CPM_tLB':   [pb_d_full.loc[md_d['Origin']=='tL/B', g].mean() for g in cand_hvgs],
        'Mean_Log2CPM_mLN':   [pb_d_full.loc[md_d['Origin']=='mLN', g].mean() for g in cand_hvgs]
    }).dropna().sort_values('Abs_T', ascending=False)
    feat_tab['BH_FDR_Q'] = multipletests(feat_tab['Nominal_P'], method='fdr_bh')[1]
    feat_tab.head(50).to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_6.csv'), index=False)

    top10_df = feat_tab.head(10).copy()
    top10 = top10_df['Gene'].tolist()
    signs = dict(zip(top10_df['Gene'], top10_df['Sign_Weight_w'].astype(float)))

    fig5, ax5 = plt.subplots(figsize=(8.2, 5.4))
    p5 = top10_df.sort_values('Welch_T_Primary_vs_mLN', ascending=True)
    ax5.barh(p5['Gene'], p5['Welch_T_Primary_vs_mLN'],
             color=['#D62828' if v < 0 else '#1D3557' for v in p5['Welch_T_Primary_vs_mLN']], edgecolor='black')
    ax5.axvline(0, color='black', lw=1.2)
    ax5.set_xlabel('Patient Pseudo-Bulk Welch t-Statistic (+ Primary Enriched / - mLN Enriched)', fontweight='bold')
    sns.despine(ax=ax5)
    fig5.tight_layout()
    fig5.savefig(os.path.join(FIG_DIR, 'Figure_5_ML_Features.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig5)

    lock_rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42).fit(R_d_all[top10], y_d)
    sc_lock = StandardScaler().fit(R_d_all[top10])
    lock_lr = LogisticRegression(class_weight='balanced', random_state=42).fit(sc_lock.transform(R_d_all[top10]), y_d)

    md_m['Locked_RF_Prob'] = lock_rf.predict_proba(R_m_all[top10])[:, 1]
    md_m['Locked_LogReg_Prob'] = lock_lr.predict_proba(sc_lock.transform(R_m_all[top10]))[:, 1]
    z_ext = pb_m_full[top10].apply(lambda x: (x - x.mean()) / x.std(), axis=0)
    s10_raw = (sum(signs[g] * z_ext[g] for g in top10) / len(top10)).values
    md_m['Signed_S10_Primary_Z'] = (s10_raw - s10_raw.mean()) / s10_raw.std()
    md_m['Neg_S10_Met_Score'] = -md_m['Signed_S10_Primary_Z']
    for g in top10:
        md_m[g + '_Log2CPM'] = pb_m_full[g].values
    md_m.to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_11.csv'), index=False)

    u_pats = md_m['Patient'].unique()
    b_rf, b_lr, b_s10 = [], [], []
    for _ in range(2000):
        sp = rng.choice(u_pats, size=len(u_pats), replace=True)
        sb = pd.concat([md_m[md_m['Patient'] == p] for p in sp], ignore_index=True)
        if sb['Is_Met'].nunique() == 2:
            b_rf.append(roc_auc_score(sb['Is_Met'], sb['Locked_RF_Prob']))
            b_lr.append(roc_auc_score(sb['Is_Met'], sb['Locked_LogReg_Prob']))
            b_s10.append(roc_auc_score(sb['Is_Met'], sb['Neg_S10_Met_Score']))

    auc_rf_e = roc_auc_score(md_m['Is_Met'], md_m['Locked_RF_Prob'])
    auc_lr_e = roc_auc_score(md_m['Is_Met'], md_m['Locked_LogReg_Prob'])
    auc_s10_e = roc_auc_score(md_m['Is_Met'], md_m['Neg_S10_Met_Score'])

    pat_ext = md_m.groupby(['Patient', 'Is_Met'])[['Signed_S10_Primary_Z', 'AQP1_Log2CPM', 'SFTPC_Log2CPM', 'FSCN1_Log2CPM']].mean().reset_index()
    p0_lbl = f"Primary Lung\n(n={(pat_ext['Is_Met']==0).sum()} patients)"
    p1_lbl = f"Metastatic Site\n(n={(pat_ext['Is_Met']==1).sum()} patients)"
    pat_ext['Group'] = np.where(pat_ext['Is_Met']==1, p1_lbl, p0_lbl)

    fig6 = plt.figure(figsize=(13.6, 8.0))
    gs6 = fig6.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], hspace=0.36, wspace=0.32)
    ax_r6 = fig6.add_subplot(gs6[:, 0])
    for col_pr, clr, ls_s, lbl_pr, boot_arr, auc_v in [
        ('Locked_RF_Prob', '#457B9D', '-', 'Locked 10-Gene RF', b_rf, auc_rf_e),
        ('Locked_LogReg_Prob', '#1D3557', '-.', 'Locked 10-Gene LogReg', b_lr, auc_lr_e),
        ('Neg_S10_Met_Score', '#D62828', '-', 'Signed S10 Depletion', b_s10, auc_s10_e)
    ]:
        fp, tp_r, _ = roc_curve(md_m['Is_Met'], md_m[col_pr])
        ax_r6.plot(fp, tp_r, color=clr, lw=2.2, ls=ls_s,
                   label=f"{lbl_pr}\nAUC = {auc_v:.3f} (95% CI: {np.percentile(boot_arr,2.5):.2f}–{np.percentile(boot_arr,97.5):.2f})")
    ax_r6.plot([0, 1], [0, 1], 'k--', lw=1.0, alpha=0.6)
    ax_r6.set_xlabel('False Positive Rate (1 - Specificity)', fontweight='bold')
    ax_r6.set_ylabel('True Positive Rate (Sensitivity)', fontweight='bold')
    ax_r6.set_title('A. Held-Out Pure Malignant Validation\n(PRJNA591860: 32 Biopsies, 22 Patients)', fontweight='bold')
    ax_r6.legend(loc='lower right', fontsize=9.2, frameon=True)
    sns.despine(ax=ax_r6)

    for col_p, lbl_p, (ri, ci) in [('Signed_S10_Primary_Z', 'B. Signed S10 Score', (0, 1)),
                                   ('AQP1_Log2CPM', 'C. AQP1 (Log2 CPM+1)', (0, 2)),
                                   ('SFTPC_Log2CPM', 'D. SFTPC (Log2 CPM+1)', (1, 1)),
                                   ('FSCN1_Log2CPM', 'E. FSCN1 (Log2 CPM+1)', (1, 2))]:
        ax_p = fig6.add_subplot(gs6[ri, ci])
        pv_pat = mannwhitneyu(pat_ext[pat_ext['Is_Met']==1][col_p], pat_ext[pat_ext['Is_Met']==0][col_p])[1]
        sns.boxplot(data=pat_ext, x='Group', y=col_p, order=[p0_lbl, p1_lbl], palette=['#457B9D', '#D62828'], width=0.46, fliersize=0, ax=ax_p)
        sns.stripplot(data=pat_ext, x='Group', y=col_p, order=[p0_lbl, p1_lbl], color='black', size=5.5, jitter=0.14, alpha=0.8, ax=ax_p)
        ax_p.set_xlabel(''); ax_p.set_ylabel('')
        ax_p.set_title(f"{lbl_p}\n(Patient-level MW p = {pv_pat:.4f})", fontweight='bold', fontsize=10.8)
        sns.despine(ax=ax_p)
    fig6.savefig(os.path.join(FIG_DIR, 'Figure_6_External_Biopsy_Validation.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig6)
    print("--- SCRIPT 03 COMPLETE ---")

if __name__ == "__main__":
    main()
