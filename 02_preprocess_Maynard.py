import os
import pandas as pd
import scanpy as sc
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
os.makedirs(DATA_DIR, exist_ok=True)

def main():
    print("--- SCRIPT 02: PRJNA591860 (30 PATIENTS) AUDIT & MALIGNANT ISOLATION MANIFEST ---")
    ad_m = sc.read_h5ad(os.path.join(DATA_DIR, 'maynard_annotated.h5ad'))
    obs_m = ad_m.obs.copy()

    obs_m['Clean_Patient_ID'] = obs_m['patient_id'].astype(str).str.replace('_NAT', '', regex=False)
    is_nat = (obs_m['patient_id'].astype(str).str.endswith('_NAT') |
              (obs_m['sample_type'].astype(str) == 'NAT') |
              (obs_m['pathlogy_review'].astype(str) == 'normal'))
    norm_clusters = {'7', '10', '11', '18', '22'}

    obs_m['Is_NAT_or_Normal_Sample'] = is_nat
    obs_m['Is_Malignant_Epithelial'] = (
        (obs_m['general_annotation'].astype(str).str.lower() == 'epithelial') &
        (~is_nat) &
        (~obs_m['main_seurat_cluster'].astype(str).isin(norm_clusters))
    )
    obs_m['Is_NonMalignant_Epithelial'] = (
        (obs_m['general_annotation'].astype(str).str.lower() == 'epithelial') &
        (~obs_m['Is_Malignant_Epithelial'])
    )
    obs_m['Is_Immune'] = obs_m['general_annotation'].astype(str).str.lower() == 'immune'

    manifest = obs_m.groupby(
        ['Clean_Patient_ID', 'patient_id', 'sample_name', 'driver_gene', 'driver_mutation',
         'biopsy_site', 'primary_or_metastaic', 'analysis', 'treatment', 'Is_NAT_or_Normal_Sample'],
        dropna=False, observed=True
    ).agg(
        Total_Cells=('Is_Immune', 'count'),
        Malignant_Epithelial_Cells=('Is_Malignant_Epithelial', 'sum'),
        Excluded_Normal_Epithelial_Cells=('Is_NonMalignant_Epithelial', 'sum'),
        Immune_Cells=('Is_Immune', 'sum')
    ).reset_index()

    manifest = manifest[manifest['Total_Cells'] > 0].sort_values(['Clean_Patient_ID', 'sample_name'])
    out_csv = os.path.join(DATA_DIR, 'Supplementary_Data_10.csv')
    manifest.to_csv(out_csv, index=False)
    print(f"Exported {len(manifest)} specimens across {manifest['Clean_Patient_ID'].nunique()} unique patients to {out_csv}")
    print("--- SCRIPT 02 COMPLETE ---")

if __name__ == "__main__":
    main()
