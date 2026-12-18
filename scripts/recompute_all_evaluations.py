"""
recompute_all_evaluations.py (fixed stems)
=========================================
"""

import os, json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import r2_score
import cv2

BASE = Path(__file__).resolve().parent.parent
ANN_DIR = BASE / "test_35_annotations"
IMG_DIR = BASE / "test_35_images"
META_PATH = BASE / "data" / "splits" / "independent_test_35_metadata.json"
MASTER_CSV = BASE / "results" / "test_35" / "test_35_evaluation_master.csv"
DEEPLAB_CSV = BASE / "results" / "test_35" / "test_35_deeplabv3plus_detailed_comparison.csv"

# 1. Load metadata to get all 35 images
with open(META_PATH, "r") as f:
    meta = json.load(f)

print(f"Loaded {len(meta)} metadata items.")

# Compute current GT severity directly from disk
gt_records = {}
for item in meta:
    stem = Path(item['extracted_file']).stem
    cls = item['class_code'] if 'class_code' in item else item['class']
    leaf_p = ANN_DIR / f"{stem}_leaf.png"
    les_p  = ANN_DIR / f"{stem}_lesion.png"
    
    leaf = cv2.imread(str(leaf_p), cv2.IMREAD_GRAYSCALE)
    les  = cv2.imread(str(les_p), cv2.IMREAD_GRAYSCALE)
    if leaf is None or les is None:
        print(f"Error loading {stem}: leaf={leaf is not None}, les={les is not None}")
        continue
    leaf_mask = leaf > 0
    les_mask  = les > 0
    sev = 100.0 * np.sum(les_mask) / max(np.sum(leaf_mask), 1)
    gt_records[stem] = {
        'class': cls,
        'gt_sev': sev,
        'leaf_px': int(np.sum(leaf_mask)),
        'les_px': int(np.sum(les_mask)),
        'extracted_file': item['extracted_file']
    }

print(f"Computed GT severity for {len(gt_records)} images.")

# 2. Update DualTaskUNet Master CSV
df_master = pd.read_csv(MASTER_CSV)
print(f"Loaded Master CSV: {len(df_master)} rows.")

# Map updated GT to df_master
df_master['sev_gt_updated'] = df_master['image_id'].map(lambda x: gt_records[x]['gt_sev'] if x in gt_records else np.nan)
df_master['abs_error_updated'] = (df_master['sev_pred'] - df_master['sev_gt_updated']).abs()

df_master.to_csv(BASE / "results" / "test_35" / "test_35_evaluation_master_updated.csv", index=False)
print("Saved test_35_evaluation_master_updated.csv")

# Print DualTaskUNet pipelines performance (per pipeline average across 5 folds)
print("\n" + "="*80)
print("DUALTASKUNET PIPELINES WITH UPDATED GT (Averaged across 5 folds)")
print("="*80)
pipeline_summary = []
for p in ['A_raw', 'A_gated', 'B_raw', 'B_gated', 'C_raw', 'C_gated', 'D_raw', 'D_gated']:
    sub = df_master[df_master['pipeline'] == p]
    ens = sub.groupby(['image_id', 'class'])[['sev_gt_updated', 'sev_pred']].mean().reset_index()
    ens['abs_err'] = (ens['sev_pred'] - ens['sev_gt_updated']).abs()
    
    mae = ens['abs_err'].mean()
    med = ens['abs_err'].median()
    r2 = r2_score(ens['sev_gt_updated'], ens['sev_pred'])
    spearman, _ = stats.spearmanr(ens['sev_gt_updated'], ens['sev_pred'])
    pearson, _ = stats.pearsonr(ens['sev_gt_updated'], ens['sev_pred'])
    
    by_cls = ens.groupby('class')['abs_err'].mean().to_dict()
    
    pipeline_summary.append({
        'pipeline': p,
        'MAE': mae,
        'Median': med,
        'R2': r2,
        'Spearman': spearman,
        'Pearson': pearson,
        'BLS': by_cls.get('BLS', np.nan),
        'DM': by_cls.get('DM', np.nan),
        'HL': by_cls.get('HL', np.nan),
        'MD': by_cls.get('MD', np.nan),
        'PM': by_cls.get('PM', np.nan)
    })

df_pipe = pd.DataFrame(pipeline_summary)
print(df_pipe.to_string(index=False))

# 3. DeepLabV3+ Comparison
print("\n" + "="*80)
print("DEEPLABV3PLUS EVALUATION SUMMARY (From test_35_deeplabv3plus_detailed_comparison.csv)")
print("="*80)
df_dl = pd.read_csv(DEEPLAB_CSV)

for pred_col, err_col, label in [('pred_default', 'err_default', 'DeepLabV3+ Default (tau=0.50)'),
                                 ('pred_calibrated', 'err_calibrated', 'DeepLabV3+ Calibrated (tau=0.75)')]:
    mae = df_dl[err_col].mean()
    med = df_dl[err_col].median()
    r2 = r2_score(df_dl['gt_sev'], df_dl[pred_col])
    spearman, _ = stats.spearmanr(df_dl['gt_sev'], df_dl[pred_col])
    pearson, _ = stats.pearsonr(df_dl['gt_sev'], df_dl[pred_col])
    by_cls = df_dl.groupby('class')[err_col].mean().to_dict()
    
    print(f"\n--- {label} ---")
    print(f"Overall MAE: {mae:.2f} pp | Median: {med:.2f} pp | R2: {r2:.4f} | Spearman: {spearman:.4f} | Pearson: {pearson:.4f}")
    print(f"Per-class MAE: BLS={by_cls.get('BLS', 0):.2f}, DM={by_cls.get('DM', 0):.2f}, HL={by_cls.get('HL', 0):.2f}, MD={by_cls.get('MD', 0):.2f}, PM={by_cls.get('PM', 0):.2f}")
    
    s1 = df_dl[df_dl['class'].isin(['BLS', 'HL'])][err_col].mean()
    s2 = df_dl[df_dl['class'].isin(['DM', 'MD'])][err_col].mean()
    pm = df_dl[df_dl['class'] == 'PM'][err_col].mean()
    print(f"Stratum 1 (Discrete Spot: BLS + HL): {s1:.2f} pp")
    print(f"Stratum 2 (Diffuse Systemic: DM + MD): {s2:.2f} pp")
    print(f"Powdery Mildew: {pm:.2f} pp")

# 4. Statistical comparison: DualTaskUNet B_raw vs DeepLabV3+ Calibrated
sub_b = df_master[df_master['pipeline'] == 'B_raw'].groupby(['image_id'])[['sev_gt_updated', 'sev_pred']].mean().reset_index()
# Map image_id to extracted_file
sub_b['extracted_file'] = sub_b['image_id'].map(lambda x: gt_records[x]['extracted_file'])
merged = pd.merge(df_dl, sub_b, left_on='image_file', right_on='extracted_file')
merged['err_dualtask_b'] = (merged['sev_pred'] - merged['sev_gt_updated']).abs()

w_stat, w_p = stats.wilcoxon(merged['err_dualtask_b'], merged['err_calibrated'])
print("\n" + "="*80)
print(f"Wilcoxon signed-rank test (DualTaskUNet B_raw vs DeepLabV3+ Calibrated): W={w_stat:.1f}, p={w_p:.4e}")
print(f"DualTaskUNet B_raw MAE: {merged['err_dualtask_b'].mean():.2f} pp vs DeepLabV3+ Calibrated: {merged['err_calibrated'].mean():.2f} pp")

# Bootstrap 95% CI for DeepLabV3+ Calibrated MAE
rng = np.random.default_rng(42)
boot_maes = [rng.choice(merged['err_calibrated'].values, size=len(merged), replace=True).mean() for _ in range(2000)]
ci_low, ci_high = np.percentile(boot_maes, [2.5, 97.5])
print(f"DeepLabV3+ Calibrated 95% Bootstrap CI: [{ci_low:.2f}, {ci_high:.2f}] pp")

boot_b = [rng.choice(merged['err_dualtask_b'].values, size=len(merged), replace=True).mean() for _ in range(2000)]
ci_low_b, ci_high_b = np.percentile(boot_b, [2.5, 97.5])
print(f"DualTaskUNet B_raw 95% Bootstrap CI: [{ci_low_b:.2f}, {ci_high_b:.2f}] pp")
