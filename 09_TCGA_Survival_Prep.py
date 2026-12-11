import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test, logrank_test
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
FIG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11.5

def main():
    print("--- SCRIPT 09: AUDITABLE CONFIRMED NO-NEOADJUVANT TCGA-LUAD SIGNED S10 SURVIVAL ---")
    tcga_sub = os.path.join(DATA_DIR, 'tcga_luad', 'luad_tcga_pan_can_atlas_2018')
    tcga_dir = tcga_sub if os.path.exists(os.path.join(tcga_sub, 'data_mrna_seq_v2_rsem.txt')) else DATA_DIR

    s6 = pd.read_csv(os.path.join(DATA_DIR, 'Supplementary_Data_6.csv')).head(10)
    top10 = s6['Gene'].astype(str).tolist()
    signs = dict(zip(s6['Gene'].astype(str), s6['Sign_Weight_w'].astype(float)))

    clin = pd.read_csv(os.path.join(tcga_dir, 'data_clinical_patient.txt'), sep='\t', skiprows=4)
    egfr = pd.read_csv(os.path.join(DATA_DIR, 'egfr_status.txt'), sep='\t')
    ecol = [c for c in egfr.columns if 'EGFR' in c.upper()][0]
    e_ids = egfr[pd.to_numeric(egfr[ecol], errors='coerce') == 1].iloc[:, 0].astype(str).str.split(':').str[-1].str[:12].unique()

    trt_p = os.path.join(tcga_dir, 'data_timeline_treatment.txt')
    trt_pats = set(pd.read_csv(trt_p, sep='\t')['PATIENT_ID'].unique()) if os.path.exists(trt_p) else set()

    c_e = clin[clin['PATIENT_ID'].isin(e_ids)].copy()
    c_e['PostSurgical_Treatment_Recorded'] = np.where(c_e['PATIENT_ID'].isin(trt_pats), 'Yes', 'Not_Recorded')
    c_e['OS_Event'] = c_e['OS_STATUS'].apply(lambda x: 1 if '1' in str(x) else 0)
    c_e['OS_Time'] = pd.to_numeric(c_e['OS_MONTHS'], errors='coerce')
    c_e['PFS_Event'] = c_e['PFS_STATUS'].apply(lambda x: 1 if '1' in str(x) else 0)
    c_e['PFS_Time'] = pd.to_numeric(c_e['PFS_MONTHS'], errors='coerce')
    c_e['Sex_Male'] = np.where(c_e['SEX'].astype(str).str.upper() == 'MALE', 1, 0)
    c_e['Late_Stage'] = c_e['AJCC_PATHOLOGIC_TUMOR_STAGE'].apply(
        lambda s: np.nan if str(s).upper().strip() in ['NAN', '', '[NOT AVAILABLE]'] else (1 if ('III' in str(s).upper() or 'IV' in str(s).upper()) else 0))
    c_e['Age'] = pd.to_numeric(c_e['AGE'], errors='coerce')

    tcga_expr = pd.read_csv(os.path.join(tcga_dir, 'data_mrna_seq_v2_rsem.txt'), sep='\t').set_index('Hugo_Symbol')
    dt = tcga_expr.loc[top10].T.reset_index()
    dt = dt[dt['index'].str[13:15] == '01'].drop_duplicates(subset=['index'])
    dt['PATIENT_ID'] = dt['index'].str[:12]
    dt = dt.drop_duplicates(subset=['PATIENT_ID'])
    mt = pd.merge(c_e, dt, on='PATIENT_ID', how='inner')
    for g in top10:
        mt[g] = np.log2(pd.to_numeric(mt[g], errors='coerce') + 1.0)

    z_all = mt[top10].apply(lambda x: (x - x.mean()) / x.std(), axis=0)
    s_all = sum(signs[g] * z_all[g] for g in top10) / len(top10)
    mt['Signed_S10_Z'] = (s_all - s_all.mean()) / s_all.std()
    mt.rename(columns={'index': 'SAMPLE_ID'}).to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_14.csv'), index=False)

    sub_no = mt[mt['HISTORY_NEOADJUVANT_TRTYN'].astype(str).str.strip().str.upper() == 'NO'].copy()
    zn = sub_no[top10].apply(lambda x: (x - x.mean()) / x.std(), axis=0)
    sn = sum(signs[g] * zn[g] for g in top10) / len(top10)
    sub_no['Signed_S10_Z'] = (sn - sn.mean()) / sn.std()
    med_s10 = sub_no['Signed_S10_Z'].median()
    sub_no['Group'] = np.where(sub_no['Signed_S10_Z'] >= med_s10, 'High', 'Low')
    sub_no['High_Bin'] = np.where(sub_no['Group'] == 'High', 1, 0)

    cox_rows = []
    for ep, tc, ec, out_f in [('Overall Survival (OS)', 'OS_Time', 'OS_Event', 'Figure_7B_Survival_Data.csv'),
                              ('Progression-Free Survival (PFS)', 'PFS_Time', 'PFS_Event', 'Figure_9_Survival_Data.csv')]:
        su = sub_no[['PATIENT_ID', tc, ec, 'Group', 'High_Bin', 'Signed_S10_Z']].dropna()
        su = su[su[tc] > 0].copy()
        su.rename(columns={tc: 'Time', ec: 'Event'}).to_csv(os.path.join(DATA_DIR, out_f), index=False)

        lr = logrank_test(su[su['High_Bin']==1][tc], su[su['High_Bin']==0][tc],
                          event_observed_A=su[su['High_Bin']==1][ec], event_observed_B=su[su['High_Bin']==0][ec])
        for mn, vc, lrp in [('Confirmed_NoNeoadj_Univar_MedianSplit', 'High_Bin', lr.p_value),
                            ('Confirmed_NoNeoadj_Univar_Continuous_1SD', 'Signed_S10_Z', np.nan)]:
            cf = CoxPHFitter().fit(su[[tc, ec, vc]], duration_col=tc, event_col=ec)
            ph = proportional_hazard_test(cf, su[[tc, ec, vc]], time_transform='rank')
            cox_rows.append({'Endpoint': ep, 'Model': mn, 'Variable': vc, 'N': len(su), 'Events': int(su[ec].sum()),
                             'HR': cf.hazard_ratios_[vc], 'CI95_Low': np.exp(cf.confidence_intervals_.loc[vc].iloc[0]),
                             'CI95_High': np.exp(cf.confidence_intervals_.loc[vc].iloc[1]),
                             'Cox_P': cf.summary.loc[vc, 'p'], 'LogRank_P': lrp, 'Schoenfeld_PH_P': ph.summary.loc[vc, 'p']})

        sm_c = sub_no[[tc, ec, 'High_Bin', 'Signed_S10_Z', 'Age', 'Sex_Male', 'Late_Stage']].dropna()
        sm_c = sm_c[sm_c[tc] > 0].copy()
        cmc = CoxPHFitter().fit(sm_c[[tc, ec, 'Signed_S10_Z', 'Age', 'Sex_Male', 'Late_Stage']], duration_col=tc, event_col=ec)
        phc = proportional_hazard_test(cmc, sm_c[[tc, ec, 'Signed_S10_Z', 'Age', 'Sex_Male', 'Late_Stage']], time_transform='rank')
        for v in ['Signed_S10_Z', 'Age', 'Sex_Male', 'Late_Stage']:
            cox_rows.append({'Endpoint': ep, 'Model': 'Confirmed_NoNeoadj_Multivar_Continuous', 'Variable': v,
                             'N': len(sm_c), 'Events': int(sm_c[ec].sum()), 'HR': cmc.hazard_ratios_[v],
                             'CI95_Low': np.exp(cmc.confidence_intervals_.loc[v].iloc[0]),
                             'CI95_High': np.exp(cmc.confidence_intervals_.loc[v].iloc[1]),
                             'Cox_P': cmc.summary.loc[v, 'p'], 'LogRank_P': np.nan, 'Schoenfeld_PH_P': phc.summary.loc[v, 'p']})
    pd.DataFrame(cox_rows).to_csv(os.path.join(DATA_DIR, 'Supplementary_Data_13.csv'), index=False)

    tlcc_path = os.path.join(DATA_DIR, 'Figure_6A_Causality_Data.csv')
    if os.path.exists(tlcc_path):
        tlcc_df = pd.read_csv(tlcc_path)
        lags, corrs = tlcc_df.iloc[:, 0], tlcc_df.iloc[:, 1]
        opt_lag = int(round(lags.iloc[corrs.idxmax()]))
        fig7a, ax7a = plt.subplots(figsize=(7.2, 4.8))
        ax7a.plot(lags, corrs, color='#3B0F70', lw=2.8)
        ax7a.axvline(0, color='#777777', ls='--', lw=1.5, label='Zero Lag (Lag = 0)')
        ax7a.axvline(opt_lag, color='#E63946', ls='-', lw=1.8, label=f'Peak Cross-Correlation ({opt_lag:+d})')
        ax7a.set_xlabel('Lag (DPT-Ordered Steps)', fontweight='bold')
        ax7a.set_ylabel('Cross-Correlation (TBX3 vs. HOXC10)', fontweight='bold')
        ax7a.legend(loc='upper left', frameon=False)
        sns.despine(ax=ax7a); fig7a.tight_layout()
        fig7a.savefig(os.path.join(FIG_DIR, 'Figure_7A_Pseudotime_CrossCorrelation.pdf'), dpi=600, bbox_inches='tight')
        plt.close(fig7a)
    print("--- SCRIPT 09 COMPLETE ---")

if __name__ == "__main__":
    main()
