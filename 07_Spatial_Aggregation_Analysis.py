import os
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
FIG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

def main():
    rng = np.random.default_rng(42)
    print("--- SCRIPT 07: VISIUM RAW-UMI EQUAL-SPOT BLOCKS & 2D TOROIDAL SPATIAL NULL ---")
    sp_cands = [
        os.path.join(DATA_DIR, 'validation_cohorts', 'GSE267960', 'GSM8282531_S20-12254-L9', 'S20-12254-L9'),
        os.path.join(DATA_DIR, 'GSM8282531')
    ]
    sp_dir = next((p for p in sp_cands if os.path.exists(os.path.join(p, 'filtered_feature_bc_matrix.h5'))), sp_cands[0])

    sp_raw = sc.read_10x_h5(os.path.join(sp_dir, 'filtered_feature_bc_matrix.h5'))
    sp_raw.var_names_make_unique()
    tp = pd.read_csv(os.path.join(sp_dir, 'tissue_positions_list.csv'), header=None)
    if str(tp.iloc[0, 0]).lower() == 'barcode': tp = tp.iloc[1:].copy()
    tp.columns = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col']
    tp = tp.set_index('barcode')
    sh_bc = sp_raw.obs_names.intersection(tp.index)
    sp_raw = sp_raw[sh_bc].copy()

    raw_tot = np.asarray(sp_raw.X.sum(axis=1)).flatten()
    raw_ezh2 = np.asarray(sp_raw[:, 'EZH2'].X.todense()).flatten()
    raw_hoxc = np.asarray(sp_raw[:, ['HOXC9', 'HOXC10', 'HOXC11']].X.todense()).sum(axis=1).flatten()
    arow = pd.to_numeric(tp.loc[sh_bc, 'array_row']).values.astype(int)
    acol = pd.to_numeric(tp.loc[sh_bc, 'array_col']).values.astype(int)
    x_px = pd.to_numeric(tp.loc[sh_bc, 'pxl_col']).values
    y_px = pd.to_numeric(tp.loc[sh_bc, 'pxl_row']).values

    spot_e = np.log1p((raw_ezh2 / raw_tot) * 1e4)
    spot_h = np.log1p((raw_hoxc / raw_tot) * 1e4)
    act_m = (raw_ezh2 > 0) | (raw_hoxc > 0)

    epi_regs = [g for g in ['EZH2', 'SUZ12', 'EED', 'DNMT1', 'KDM6A', 'KDM6B', 'EP300', 'SMARCA4', 'BRD4'] if g in sp_raw.var_names]
    rmax, cmax = arow.max() + 1, acol.max() + 1
    grid_h = np.full((rmax, cmax), np.nan); grid_h[arow, acol] = spot_h

    s8_rows = []
    for eg in epi_regs:
        r_eg = np.asarray(sp_raw[:, eg].X.todense()).flatten()
        n_eg = np.log1p((r_eg / raw_tot) * 1e4)
        r_all, p_all = spearmanr(n_eg, spot_h)
        r_nz, p_nz = spearmanr(n_eg[act_m], spot_h[act_m])
        grid_g = np.full((rmax, cmax), np.nan); grid_g[arow, acol] = n_eg
        n_rs = []
        for _ in range(1000):
            dr, dc = rng.integers(1, rmax), rng.integers(1, cmax)
            sh_h = np.roll(np.roll(grid_h, dr, axis=0), dc, axis=1)
            vl = np.isfinite(grid_g) & np.isfinite(sh_h)
            if vl.sum() > 500: n_rs.append(spearmanr(grid_g[vl], sh_h[vl])[0])
        p_tor = (np.sum(np.abs(n_rs) >= np.abs(r_all)) + 1) / (len(n_rs) + 1)
        s8_rows.append({'Regulator': eg, 'All_Spots_Spearman_R': r_all, 'All_Spots_P': p_all,
                        'Toroidal_Spatial_Null_P': p_tor, 'NonZero_Locus_Subset_R': r_nz, 'NonZero_Locus_Subset_P': p_nz})
    s8_df = pd.DataFrame(s8_rows).sort_values('NonZero_Locus_Subset_R')
    s8_df.to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_8.csv'), index=False)

    order_idx = np.lexsort((acol, arow // 4))
    s9_rows = [
        {'Aggregation_Scale': 'Single-Spot (Non-Zero Pair Subset)', 'Spots_Per_Block': 1, 'N_Units': int(act_m.sum()),
         'Spearman_R': spearmanr(spot_e[act_m], spot_h[act_m])[0], 'P_Value': spearmanr(spot_e[act_m], spot_h[act_m])[1]},
        {'Aggregation_Scale': 'Single-Spot (All Tissue Spots)', 'Spots_Per_Block': 1, 'N_Units': len(spot_e),
         'Spearman_R': spearmanr(spot_e, spot_h)[0], 'P_Value': spearmanr(spot_e, spot_h)[1]}
    ]
    for ks in [5, 10, 20, 35, 50]:
        nb = len(order_idx) // ks
        tr_idx = order_idx[:nb * ks].reshape(nb, ks)
        eb = np.log1p((raw_ezh2[tr_idx].sum(axis=1) / raw_tot[tr_idx].sum(axis=1)) * 1e4)
        hb = np.log1p((raw_hoxc[tr_idx].sum(axis=1) / raw_tot[tr_idx].sum(axis=1)) * 1e4)
        rb, pb = spearmanr(eb, hb)
        s9_rows.append({'Aggregation_Scale': f'Equal-Spot Raw-UMI Block (k={ks})', 'Spots_Per_Block': ks,
                        'N_Units': nb, 'Spearman_R': rb, 'P_Value': pb})
    s9_df = pd.DataFrame(s9_rows)
    s9_df.to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_9.csv'), index=False)

    fig_s3, ax_s3 = plt.subplots(1, 3, figsize=(15.5, 4.3))
    p1 = ax_s3[0].scatter(x_px, y_px, c=spot_e, cmap='Reds', s=8, edgecolors='none')
    ax_s3[0].invert_yaxis(); ax_s3[0].set_aspect('equal'); ax_s3[0].xaxis.set_major_locator(plt.MaxNLocator(4))
    ax_s3[0].set_title('A. EZH2 Spatial Expression (CP10K Log1p)', fontweight='bold', fontsize=11)
    plt.colorbar(p1, ax=ax_s3[0], fraction=0.046, pad=0.04)

    p2 = ax_s3[1].scatter(x_px, y_px, c=spot_h, cmap='Blues', s=8, edgecolors='none')
    ax_s3[1].invert_yaxis(); ax_s3[1].set_aspect('equal'); ax_s3[1].xaxis.set_major_locator(plt.MaxNLocator(4))
    ax_s3[1].set_title('B. HOXC9/10/11 Spatial Expression', fontweight='bold', fontsize=11)
    plt.colorbar(p2, ax=ax_s3[1], fraction=0.046, pad=0.04)

    ax_s3[2].barh(s8_df['Regulator'], s8_df['All_Spots_Spearman_R'], color='#2A9D8F', edgecolor='black')
    ax_s3[2].axvline(0, color='black', lw=1.0)
    ax_s3[2].set_title('C. Un-Truncated All-Spot Spearman R', fontweight='bold', fontsize=11)
    ax_s3[2].set_xlabel('Spearman R vs. HOXC Locus')
    sns.despine(ax=ax_s3[2])
    fig_s3.tight_layout()
    fig_s3.savefig(os.path.join(FIG_DIR, 'Supplementary_Figure_S3_Spatial_Screen.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig_s3)

    fig_s4, ax_s4 = plt.subplots(figsize=(8.6, 4.2))
    x_lbls = ['Non-Zero\nSubset (k=1)', 'All Spots\n(k=1)', 'Equal Block\n(k=5)', 'Equal Block\n(k=10)', 'Equal Block\n(k=20)', 'Equal Block\n(k=35)', 'Equal Block\n(k=50)']
    bars4 = ax_s4.bar(x_lbls, s9_df['Spearman_R'], color=['#D62828', '#1D3557'] + ['#457B9D']*5, edgecolor='black', width=0.52)
    ax_s4.axhline(0, color='black', lw=1.1)
    for bi, rv in zip(bars4, s9_df['Spearman_R']):
        ax_s4.text(bi.get_x() + bi.get_width()/2, rv + (0.03 if rv >= 0 else -0.06), f"{rv:+.3f}", ha='center', fontweight='bold', fontsize=9.5)
    ax_s4.set_ylim(-0.72, 0.25)
    ax_s4.set_ylabel('Spearman R (Block Raw-UMI -> CP10K)', fontweight='bold')
    ax_s4.set_title('Truncation- and Aggregation-Induced Correlation Reversal Across Spatial Scales', fontweight='bold', fontsize=11.5)
    sns.despine(ax=ax_s4)
    fig_s4.tight_layout()
    fig_s4.savefig(os.path.join(FIG_DIR, 'Supplementary_Figure_S4_Aggregation_Masking.pdf'), dpi=600, bbox_inches='tight')
    plt.close(fig_s4)
    print("--- SCRIPT 07 COMPLETE ---")

if __name__ == "__main__":
    main()
