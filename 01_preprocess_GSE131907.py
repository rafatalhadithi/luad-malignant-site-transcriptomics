import os
import re
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
    print("--- SCRIPT 01: GSE131907 CNV-MALIGNANT & TME COMPARTMENT PROFILING ---")
    ad_d = sc.read_h5ad(os.path.join(DATA_DIR, 'GSE131907_FINAL_ANNOTATED.h5ad'))
    raw_d = ad_d.raw.to_adata()
    raw_d.obs = ad_d.obs.copy()
    ad_d.obs['Patient_ID'] = ad_d.obs['Sample'].apply(get_patient_id)

    mal_subs = {'tS1', 'tS2', 'tS3', 'Malignant cells'}
    norm_epi_subs = {'AT1', 'AT2', 'Club', 'Ciliated'}

    def refine_compartment(row):
        ct, cs = str(row['Cell_type']), str(row['Cell_subtype'])
        if cs in mal_subs:
            return 'Malignant Epithelial (CNV+)'
        if ct == 'Epithelial cells' or cs in norm_epi_subs:
            return 'Non-Malignant Epithelial'
        if ct in ['T lymphocytes', 'NK cells', 'Myeloid cells', 'B lymphocytes']:
            return ct
        return 'Stromal / Other'

    ad_d.obs['Refined_Compartment'] = pd.Categorical(
        ad_d.obs.apply(refine_compartment, axis=1),
        categories=['Malignant Epithelial (CNV+)', 'Non-Malignant Epithelial', 'T lymphocytes',
                    'Myeloid cells', 'B lymphocytes', 'NK cells', 'Stromal / Other']
    )
    anat_map = {
        'nLung': 'Normal Control (nLung/nLN)', 'nLN': 'Normal Control (nLung/nLN)',
        'tLung': 'Primary Lung Surgical (tLung)', 'tL/B': 'Primary Bronchus EBUS (tL/B)',
        'mLN': 'Metastatic LN EBUS (mLN)', 'PE': 'Pleural Effusion (PE)', 'mBrain': 'Brain Metastasis (mBrain)'
    }
    ad_d.obs['Specimen_Group'] = pd.Categorical(
        ad_d.obs['Sample_Origin'].astype(str).map(anat_map),
        categories=['Normal Control (nLung/nLN)', 'Primary Lung Surgical (tLung)', 'Primary Bronchus EBUS (tL/B)',
                    'Metastatic LN EBUS (mLN)', 'Pleural Effusion (PE)', 'Brain Metastasis (mBrain)']
    )

    fig1, ax1 = plt.subplots(1, 2, figsize=(15.2, 5.6))
    sc.pl.umap(ad_d, color='Refined_Compartment',
               palette=['#D62828', '#2A9D8F', '#1D3557', '#E9C46A', '#6A4C93', '#F4A261', '#D9D9D9'],
               ax=ax1[0], show=False, title='A. CNV-Confirmed Malignant & TME Compartments', frameon=True)
    sc.pl.umap(ad_d, color='Specimen_Group',
               palette=['#2A9D8F', '#457B9D', '#1D3557', '#E63946', '#F4A261', '#8D99AE'],
               ax=ax1[1], show=False, title='B. Anatomical Specimen & Sampling Modality', frameon=True)
    fig1.tight_layout()
    fig1.savefig(os.path.join(FIG_DIR, 'Figure_1_Microenvironment_UMAP.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig1)

    raw_d.var['mt'] = raw_d.var_names.str.upper().str.startswith('MT-')
    sc.pp.calculate_qc_metrics(raw_d, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
    rng = np.random.default_rng(42)
    qc_sub = raw_d.obs.iloc[rng.choice(raw_d.n_obs, size=min(15000, raw_d.n_obs), replace=False)]

    fig_s1, axes_s1 = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for ax_i, (cq, tq, clq, ylq) in zip(axes_s1, [
        ('n_genes_by_counts', 'A. Detected Genes per Cell', '#457B9D', 'Number of Detected Genes'),
        ('total_counts', 'B. Summed Normalized Expression', '#2A9D8F', 'Summed log1p(CP10K) Signal'),
        ('pct_counts_mt', 'C. Mitochondrial Transcript Fraction', '#E63946', 'Mitochondrial Fraction (%)')
    ]):
        sns.violinplot(y=qc_sub[cq], color=clq, ax=ax_i, inner='quartile', cut=0)
        ax_i.set_title(tq, fontweight='bold', fontsize=11.5)
        ax_i.set_ylabel(ylq, fontsize=11, fontweight='bold')
        sns.despine(ax=ax_i)
    fig_s1.tight_layout()
    fig_s1.savefig(os.path.join(FIG_DIR, 'Supplementary_Figure_S1_QC_Metrics.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig_s1)

    raw_d.obs['Refined_Compartment'] = ad_d.obs['Refined_Compartment']
    raw_s2 = raw_d[raw_d.obs['Refined_Compartment'] != 'Stromal / Other'].copy()
    raw_s2.obs['Refined_Compartment'] = raw_s2.obs['Refined_Compartment'].cat.remove_unused_categories()
    s2_markers = [g for g in ['EPCAM', 'KRT8', 'KRT18', 'KRT19', 'AGER', 'SFTPC', 'SCGB1A1', 'FOXJ1',
                              'PTPRC', 'CD3D', 'NKG7', 'CD68', 'LYZ', 'CD79A', 'MS4A1'] if g in raw_s2.var_names]
    dp = sc.pl.dotplot(raw_s2, s2_markers, groupby='Refined_Compartment', standard_scale='var',
                       swap_axes=True, show=False, return_fig=True, figsize=(7.2, 7.2))
    dp.savefig(os.path.join(FIG_DIR, 'Supplementary_Figure_S2_MultiMarker_Dotplot.pdf'), dpi=600, bbox_inches='tight')
    plt.close('all')
    print("--- SCRIPT 01 COMPLETE ---")

if __name__ == "__main__":
    main()
