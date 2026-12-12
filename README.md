# Anatomical-Site Malignant Epithelial Profiling in Lung Adenocarcinoma

This repository contains the reproducible Python and R pipeline for ***"Multi-Modal Single-Cell and Spatial Transcriptomic Profiling of Anatomical-Site-Associated Malignant Epithelial States in Lung Adenocarcinoma."***

## Overview
This hypothesis-generating framework isolates CNV-confirmed (`GSE131907`) and normal-cluster-excluded (`PRJNA591860`) malignant epithelial cells to evaluate anatomical-site-associated transcriptional programs while controlling for residual non-malignant lung epithelium, sampling modality (`Surgical` vs. `EBUS`), donor clustering, and spatial UMI aggregation scales.

## Data Availability

### 1. Pre-Processed Single-Cell Objects (Zenodo)
Download `GSE131907_FINAL_ANNOTATED.h5ad` and `maynard_annotated.h5ad` from Zenodo and place both in `data/`:  
**https://zenodo.org/records/23512899?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjExYzFlMTBmLTdmYmQtNGVhNS1iYmNmLTIzODkzYTBhNzJiMCIsImRhdGEiOnt9LCJyYW5kb20iOiIyYjFlZGVmMzhmM2U0NTc3Zjc2MjcwZmFiNmZhMjNmYiJ9.swjgBGwqWAyDnL36unSsdy-QABep7NpuI5vfd9EXKQFYFfd85yO8PhYS5ApYlXvnYG4aS6M1-jUZCCu5Soljhw**

### 2. Included Lightweight Input Files (in `data/`)
* **`egfr_status.txt`:** cBioPortal somatic *EGFR* mutation query table for TCGA-LUAD Pan-Cancer Atlas 2018 (*N* = 566 LUAD; *n* = 84 *EGFR*-mutant).
* **`Figure_6A_Causality_Data.csv`:** Pre-computed DPT-ordered lagged Pearson cross-correlation series (`Lag` vs. `Correlation`) between *TBX3* and *HOXC10* in `GSE131907` (retains legacy filename for script compatibility; plots **Figure 7A** as a descriptive, non-causal association).

### 3. Public Raw Accessions
* **Discovery scRNA-seq Atlas:** `GSE131907` (Kim et al., 2020)
* **External Multi-Biopsy scRNA-seq Cohort:** `PRJNA591860` (Maynard et al., 2020)
* **10x Visium Spatial Dataset:** `GSE267960` / `GSM8282531` (Hong et al., 2025; place SpaceRanger output in `data/GSM8282531/` or `data/validation_cohorts/GSE267960/GSM8282531_S20-12254-L9/S20-12254-L9/`)
* **TCGA-LUAD Cohort:** Pan-Cancer Atlas 2018 via cBioPortal (`data_clinical_patient.txt`, `data_timeline_treatment.txt`, `data_mrna_seq_v2_rsem.txt`)

---

## Sequential Supplementary Data Mapping (1 to 14)

| File Name | Description |
| :--- | :--- |
| `Supplementary_Data_1.csv` | Malignant-only specimen-summed pseudo-bulk `log2(CPM + 1)` OLS DGE (`GSE131907`: overall & EBUS modality-matched). |
| `Supplementary_Data_2.csv` | `GSE131907` malignant-only preranked Hallmark GSEA (overall & modality-adjusted). |
| `Supplementary_Data_3.csv` | Sample-balanced malignant-only PAGA connectivity matrix (`tLung`, `tL/B`, `mLN`; <=200 cells/patient). |
| `Supplementary_Data_4.csv` | Sample-balanced malignant DPT 3x3 KNN/PCA sensitivity & 22-fold leave-one-patient-out (`LOPO`) audit. |
| `Supplementary_Data_5.csv` | Discovery 5-fold patient-grouped CV metrics (`Patient_ID` [22 patients] & `Suffix_ID` [19 clusters]). |
| `Supplementary_Data_6.csv` | Top 50 tumor-intrinsic malignant features (>=10% malignant detection), locked *S*10 weights `w_g`, & compartment means. |
| `Supplementary_Data_7.csv` | Malignant-ligand to immune-subtype-receptor co-expression with 2,000-resample patient-clustered simultaneous 95% CIs. |
| `Supplementary_Data_8.csv` | Visium `GSM8282531` all-spot and non-zero-subset correlations with 1,000-shift 2D toroidal spatial null *p*-values. |
| `Supplementary_Data_9.csv` | Visium `GSM8282531` raw-UMI equal-spot-count (`k = 1` to `50` spots/block) block-normalized correlations. |
| `Supplementary_Data_10.csv` | Complete `PRJNA591860` 49-specimen / 30-unique-patient clinical, `_NAT`/normal-exclusion, & malignant cell-count manifest. |
| `Supplementary_Data_11.csv` | `PRJNA591860` held-out malignant validation table (32 biopsies, 22 patients), locked classifier probabilities, & signed *S*10. |
| `Supplementary_Data_12.csv` | `PRJNA591860` malignant-only covariate-adjusted (`therapy`, `EGFR`, `cell count`) Hallmark GSEA summary. |
| `Supplementary_Data_13.csv` | Confirmed `No`-neoadjuvant *EGFR*-mutant TCGA-LUAD univariable/multivariable Cox models & Schoenfeld PH tests. |
| `Supplementary_Data_14.csv` | Auditable patient-level *EGFR*-mutant TCGA-LUAD primary (`-01`) dataset (*n* = 80) with treatment/stage disclosures & *S*10. |

---

## Pipeline Execution (`notebooks/`)
1. `01_preprocess_GSE131907.py` — CNV-malignant vs. non-malignant epithelial & immune validation (Figure 1, Supp Figs S1–S2).
2. `02_preprocess_Maynard.py` — Reconciles 49 specimens to 30 unique patients & audits normal/NAT exclusion (`Supplementary_Data_10.csv`).
3. `03_ML_Patient_CV.py` — Patient-grouped 5-fold CV, locked signed *S*10 signature, & patient-clustered external validation (`Supplementary_Data_5.csv`, `6.csv`, `11.csv`; Figures 5–6).
4. `04_PseudoBulk_GSEA.py` — Linear-summed malignant pseudo-bulk OLS DGE & covariate-adjusted Hallmark GSEA (`Supplementary_Data_1.csv`, `2.csv`, `12.csv`; Figure 2).
5. `05_PAGA_Trajectory.py` — Sample-balanced malignant DPT/PAGA & 22-fold LOPO audit (`Supplementary_Data_3.csv`, `4.csv`; Figure 3).
6. `06_Biopsy_Ligand_Receptor.py` — Malignant-to-immune-subtype co-expression with patient-clustered bootstrap CIs (`Supplementary_Data_7.csv`; Figure 4).
7. `07_Spatial_Aggregation_Analysis.py` — Raw-UMI equal-spot Visium block normalization & 2D toroidal spatial nulls (`Supplementary_Data_8.csv`, `9.csv`; Supp Figs S3–S4).
8. `08_PPI_Network_Generator.py` — Medium-confidence STRING (>= 0.400) functional network manually colored by discovery direction (Figure 8).
9. `09_TCGA_Survival_Prep.py` — Confirmed `No`-neoadjuvant *EGFR*-mutant TCGA-LUAD signed *S*10 Cox models (`Supplementary_Data_13.csv`, `14.csv`; Figure 7A).
10. `10_Plot_Survival_R.R` — R `survival` / `survminer` Kaplan–Meier curves for OS (Figure 7B) and PFS (Figure 9).

## Tested Environment
Python 3.9.25 (`scanpy==1.10.3`, `anndata==0.10.9`, `pandas==2.3.3`, `numpy==2.0.2`, `scipy==1.13.1`, `scikit-learn==1.6.1`, `decoupler==1.9.0`, `gseapy==1.3.1`, `lifelines==0.30.0`, `statsmodels==0.14.6`, `networkx==3.2.1`, `matplotlib==3.9.4`, `seaborn==0.13.2`) and R 4.5.3 (`survival==3.8.12`, `survminer==0.5.2`, `ggplot2==4.0.3`).
