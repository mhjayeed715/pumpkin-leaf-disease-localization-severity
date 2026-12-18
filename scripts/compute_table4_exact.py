"""
compute_table4_exact.py
========================
Compute exact values for Table IV:
MAE, SD across 35 images, Mean Bias, R2 for all pipelines.
Also compute Wilcoxon tests:
H1: B vs A (raw)
H2: B vs C (raw)
H3: B vs D (raw)
H4: B vs B+Gate
DeepLabV3+ cal vs B_raw
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import r2_score
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
df_master = pd.read_csv(BASE / "results" / "test_35" / "test_35_evaluation_master_updated.csv")
df_dl = pd.read_csv(BASE / "results" / "test_35" / "test_35_deeplabv3plus_detailed_comparison.csv")

pipelines = ['A_raw', 'A_gated', 'B_raw', 'B_gated', 'C_raw', 'C_gated', 'D_raw', 'D_gated']
results = []

ens_dict = {}
for p in pipelines:
    sub = df_master[df_master['pipeline'] == p]
    ens = sub.groupby(['image_id', 'class'])[['sev_gt_updated', 'sev_pred']].mean().reset_index()
    ens['abs_err'] = (ens['sev_pred'] - ens['sev_gt_updated']).abs()
    ens['bias'] = ens['sev_pred'] - ens['sev_gt_updated']
    ens_dict[p] = ens
    
    mae = ens['abs_err'].mean()
    pf_mae = sub.groupby('image_id')['abs_error_updated'].mean().mean()
    sd = ens['abs_err'].std()
    bias = ens['bias'].mean()
    r2 = r2_score(ens['sev_gt_updated'], ens['sev_pred'])
    results.append({
        'pipeline': p,
        'MAE': mae,
        'PerFoldMAE': pf_mae,
        'SD': sd,
        'Bias': bias,
        'R2': r2
    })

# DeepLabV3+ Default
err_def = df_dl['err_default']
bias_def = df_dl['pred_default'] - df_dl['gt_sev']
r2_def = r2_score(df_dl['gt_sev'], df_dl['pred_default'])
results.append({
    'pipeline': 'DeepLabV3+ (raw)',
    'MAE': err_def.mean(),
    'SD': err_def.std(),
    'Bias': bias_def.mean(),
    'R2': r2_def
})

# DeepLabV3+ Calibrated (tau=0.75)
err_cal = df_dl['err_calibrated']
bias_cal = df_dl['pred_calibrated'] - df_dl['gt_sev']
r2_cal = r2_score(df_dl['gt_sev'], df_dl['pred_calibrated'])
results.append({
    'pipeline': 'DeepLabV3+ (cal)',
    'MAE': err_cal.mean(),
    'SD': err_cal.std(),
    'Bias': bias_cal.mean(),
    'R2': r2_cal
})

res_df = pd.DataFrame(results)
print(res_df.to_string())

# Pre-specified Hypotheses
print("\n--- Pre-specified Hypotheses (Wilcoxon Signed-Rank) ---")
b_err = ens_dict['B_raw']['abs_err'].values
a_err = ens_dict['A_raw']['abs_err'].values
c_err = ens_dict['C_raw']['abs_err'].values
d_err = ens_dict['D_raw']['abs_err'].values
bg_err = ens_dict['B_gated']['abs_err'].values

diff_ba = b_err - a_err
diff_bc = b_err - c_err
diff_bd = b_err - d_err
diff_bg = b_err - bg_err

w_h1, p_h1 = stats.wilcoxon(b_err, a_err)
w_h2, p_h2 = stats.wilcoxon(b_err, c_err)
w_h3, p_h3 = stats.wilcoxon(b_err, d_err)
w_h4, p_h4 = stats.wilcoxon(b_err, bg_err)

print(f"H1 (B vs A): W={w_h1}, p_raw={p_h1:.4e}, mean_diff={diff_ba.mean():.2f}")
print(f"H2 (B vs C): W={w_h2}, p_raw={p_h2:.4e}, mean_diff={diff_bc.mean():.2f}")
print(f"H3 (B vs D): W={w_h3}, p_raw={p_h3:.4e}, mean_diff={diff_bd.mean():.2f}")
print(f"H4 (B vs B+Gate): W={w_h4}, p_raw={p_h4:.4e}, mean_diff={diff_bg.mean():.2f}")

# Holm step-down correction across the 4 pre-specified tests (enforcing monotonicity)
raw_p = [p_h1, p_h2, p_h3, p_h4]
names = ['H1', 'H2', 'H3', 'H4']
sorted_idx = np.argsort(raw_p)
holm_p = np.zeros(4)
running_max = 0.0
for rank, idx in enumerate(sorted_idx):
    m = 4 - rank
    adj = min(1.0, raw_p[idx] * m)
    running_max = max(running_max, adj)
    holm_p[idx] = running_max

print("\nHolm-corrected p-values (exact monotonic step-down):")
for n, rp, hp in zip(names, raw_p, holm_p):
    print(f"{n}: p_raw={rp:.6e}, p_holm={hp:.6f}")

# 95% CIs for differences (B=10000 matching paper protocol)
rng = np.random.default_rng(42)
for name, diff in [("H1 (B-A)", diff_ba), ("H2 (B-C)", diff_bc), ("H3 (B-D)", diff_bd), ("H4 (B-Bgate)", diff_bg)]:
    boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)]
    ci_l, ci_h = np.percentile(boots, [2.5, 97.5])
    print(f"{name} 95% CI (B=10000): [{ci_l:+.2f}, {ci_h:+.2f}] pp")

# Merged DeepLabV3+ vs Pipeline B_raw comparison
dl_merged = df_dl.copy()
dl_merged['image_id'] = dl_merged['image_file'].map(lambda s: Path(s).stem)
dl_merged = dl_merged.merge(ens_dict['B_raw'][['image_id', 'abs_err']], on='image_id')
w_dl_raw, p_dl_raw = stats.wilcoxon(dl_merged['err_default'], dl_merged['abs_err'])
w_dl_cal, p_dl_cal = stats.wilcoxon(dl_merged['err_calibrated'], dl_merged['abs_err'])
print(f"\nDeepLabV3+ vs B_raw (merged on image_id): raw W={w_dl_raw:.1f}, p={p_dl_raw:.4f} | cal W={w_dl_cal:.1f}, p={p_dl_cal:.4f}")
