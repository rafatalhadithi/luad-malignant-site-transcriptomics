import os
import re
import scanpy as sc
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
FIG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)

def get_patient_id(s):
    s = str(s)
    num = re.findall(r'\d+', s)[0]
    if s.startswith('LUNG_'): return "P00" + num
    elif s.startswith(('EBUS_', 'BRONCHO_', 'EFFUSION_')): return "P10" + num
    elif s.startswith('LN_'): return "P20" + num
    return "P30" + num

def main():
    rng = np.random.default_rng(42)
    print("--- SCRIPT 05: SAMPLE-BALANCED MALIGNANT CONTINUUM & LEAVE-ONE-PATIENT-OUT AUDIT ---")
    ad_d = sc.read_h5ad(os.path.join(DATA_DIR, 'GSE131907_FINAL_ANNOTATED.h5ad'))
    ad_d.obs['Patient_ID'] = ad_d.obs['Sample'].apply(get_patient_id)

    ad_mal = ad_d[(ad_d.obs['Cell_subtype'].isin({'tS1', 'tS2', 'tS3', 'Malignant cells'})) &
                  (ad_d.obs['Sample_Origin'].isin(['tLung', 'tL/B', 'mLN']))].copy()
    bal_idx = []
    for _, grp in ad_mal.obs.groupby('Patient_ID', observed=True):
        ix = grp.index.tolist()
        bal_idx.extend(rng.choice(ix, size=min(200, len(ix)), replace=False))
    bal_ad = ad_mal[bal_idx].copy()
    bal_ad.obs['Anatomical_Site'] = pd.Categorical(bal_ad.obs['Sample_Origin'].astype(str), categories=['mLN', 'tL/B', 'tLung'])

    sc.pp.neighbors(bal_ad, n_neighbors=15, n_pcs=30, random_state=42)
    sc.tl.umap(bal_ad, random_state=42)
    sc.tl.diffmap(bal_ad, random_state=42)
    tl_i = np.where(bal_ad.obs['Anatomical_Site'] == 'tLung')[0]
    tl_pca = bal_ad.obsm['X_pca'][tl_i, :30]
    bal_ad.uns['iroot'] = int(tl_i[np.argmin(np.linalg.norm(tl_pca - tl_pca.mean(axis=0), axis=1))])
    sc.tl.dpt(bal_ad)
    sc.tl.paga(bal_ad, groups='Anatomical_Site')

    cats3 = list(bal_ad.obs['Anatomical_Site'].cat.categories)
    conn3 = pd.DataFrame(bal_ad.uns['paga']['connectivities'].todense(), index=cats3, columns=cats3)
    conn3.to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_3.csv'))

    base_dpt = bal_ad.obs['dpt_pseudotime'].values.copy()
    sens_rows = []
    for k_nn in [10, 15, 30]:
        for n_pc in [20, 30, 40]:
            t_a = bal_ad.copy()
            sc.pp.neighbors(t_a, n_neighbors=k_nn, n_pcs=n_pc, random_state=42)
            sc.tl.diffmap(t_a, random_state=42)
            t_a.uns['iroot'] = bal_ad.uns['iroot']
            sc.tl.dpt(t_a)
            ok = np.isfinite(base_dpt) & np.isfinite(t_a.obs['dpt_pseudotime'].values)
            sens_rows.append({'Audit_Type': f'Grid_k{k_nn}_pc{n_pc}', 'HeldOut_Group': 'None',
                              'N_Balanced_Cells': bal_ad.n_obs, 'DPT_Spearman_vs_Baseline': round(spearmanr(base_dpt[ok], t_a.obs['dpt_pseudotime'].values[ok])[0], 4)})

    for dp_id in sorted(bal_ad.obs['Patient_ID'].unique()):
        km = (bal_ad.obs['Patient_ID'] != dp_id).values
        sub_l = bal_ad[km].copy()
        sc.pp.neighbors(sub_l, n_neighbors=15, n_pcs=30, random_state=42)
        sc.tl.diffmap(sub_l, random_state=42)
        ts = np.where(sub_l.obs['Anatomical_Site'] == 'tLung')[0]
        spca = sub_l.obsm['X_pca'][ts, :30]
        sub_l.uns['iroot'] = int(ts[np.argmin(np.linalg.norm(spca - spca.mean(axis=0), axis=1))])
        sc.tl.dpt(sub_l)
        v1, v2 = base_dpt[km], sub_l.obs['dpt_pseudotime'].values
        ok = np.isfinite(v1) & np.isfinite(v2)
        sens_rows.append({'Audit_Type': 'Leave_One_Patient_Out', 'HeldOut_Group': dp_id,
                          'N_Balanced_Cells': int(km.sum()), 'DPT_Spearman_vs_Baseline': round(spearmanr(v1[ok], v2[ok])[0], 4)})
    pd.DataFrame(sens_rows).to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_4.csv'), index=False)

    sc_colors = {'mLN': '#E63946', 'tL/B': '#2A9D8F', 'tLung': '#1D3557'}
    G_paga = nx.Graph()
    for s in cats3:
        G_paga.add_node(s, display_label=s, hex_color=sc_colors[s])
    for i in range(len(cats3)):
        for j in range(i+1, len(cats3)):
            G_paga.add_edge(cats3[i], cats3[j], weight=round(float(conn3.iloc[i, j]), 4))
    nx.write_graphml(G_paga, os.path.join(FIG_DIR, 'Figure_3C_PAGA_Connectivity.graphml'), named_key_ids=True)

    fig3, axes3 = plt.subplots(1, 3, figsize=(15.6, 4.8))
    sc.pl.umap(bal_ad, color='Anatomical_Site', palette=[sc_colors[c] for c in cats3],
               ax=axes3[0], show=False, title='A. Sample-Balanced Malignant Origin', frameon=True)
    sc.pl.umap(bal_ad, color='dpt_pseudotime', cmap='viridis',
               ax=axes3[1], show=False, title='B. Cross-Sectional DPT Similarity', frameon=True)
    ax3c = axes3[2]
    pos3 = {'tLung': (-0.65, -0.55), 'tL/B': (0.65, -0.55), 'mLN': (0.0, 0.65)}
    for u, v, d in G_paga.edges(data=True):
        w = d['weight']
        ax3c.plot([pos3[u][0], pos3[v][0]], [pos3[u][1], pos3[v][1]], color='#333333', lw=max(1.2, w * 10), zorder=1)
        ax3c.text((pos3[u][0]+pos3[v][0])/2, (pos3[u][1]+pos3[v][1])/2, f"{w:.3f}", fontsize=9.5, fontweight='bold',
                  ha='center', va='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='gray'), zorder=3)
    for nk, (px, py) in pos3.items():
        ax3c.scatter(px, py, s=1300, color=sc_colors[nk], edgecolors='black', linewidths=1.5, zorder=4)
        ax3c.text(px, py, nk, color='white', fontweight='bold', fontsize=10.5, ha='center', va='center', zorder=5)
    ax3c.set_xlim(-1.1, 1.1); ax3c.set_ylim(-1.0, 1.05); ax3c.set_xticks([]); ax3c.set_yticks([])
    ax3c.set_title('C. Sample-Balanced Malignant PAGA', fontweight='bold')
    fig3.tight_layout()
    fig3.savefig(os.path.join(FIG_DIR, 'Figure_3_Transcriptomic_Continuum.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig3)
    print("--- SCRIPT 05 COMPLETE ---")

if __name__ == "__main__":
    main()
