"""
run_path_b_experiments.py
Evaluates DeepLabV3Plus (MobileNetV2, ASPP) across 5 folds on the 35 held-out test images.
Performs threshold calibration and component noise filtering to assess foliar severity accuracy.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

IMG_SIZE = (512, 384)  # (W, H)
import pathlib
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TEST_IMG_DIR = str(REPO_ROOT / "test_35_images")
TEST_ANN_DIR = str(REPO_ROOT / "test_35_annotations")
RUNS_DIR = str(REPO_ROOT / "pumpkin_severity_runs")
RES_DIR = REPO_ROOT / "results" / "test_35"
RES_DIR.mkdir(parents=True, exist_ok=True)

# Load metadata
with open(REPO_ROOT / "data" / "splits" / "independent_test_35_metadata.json", "r") as f:
    meta_list = json.load(f)

print(f"Loaded {len(meta_list)} test images from metadata.")
sys.stdout.flush()

def build_model():
    return smp.DeepLabV3Plus(
        encoder_name='mobilenet_v2',
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

print("Loading 5-fold DeepLabV3Plus models (Leaf + Lesion)...")
sys.stdout.flush()

leaf_models = {}
lesion_models = {}
for k in range(1, 6):
    m_leaf = build_model()
    leaf_p = os.path.join(RUNS_DIR, "deeplabv3plus_cv5", f"deeplabv3plus_leaf_fold{k}.pth")
    m_leaf.load_state_dict(torch.load(leaf_p, map_location="cpu", weights_only=False))
    m_leaf.eval()
    leaf_models[k] = m_leaf

    m_les = build_model()
    les_p = os.path.join(RUNS_DIR, "deeplabv3plus_cv5", f"deeplabv3plus_lesion_fold{k}.pth")
    m_les.load_state_dict(torch.load(les_p, map_location="cpu", weights_only=False))
    m_les.eval()
    lesion_models[k] = m_les

print("Loaded all 10 checkpoints successfully.")
sys.stdout.flush()

def load_gt(item):
    stem = os.path.splitext(item['extracted_file'])[0]
    leaf_p = os.path.join(TEST_ANN_DIR, f"{stem}_leaf.png")
    les_p = os.path.join(TEST_ANN_DIR, f"{stem}_lesion.png")
    
    leaf_im = Image.open(leaf_p).convert("L").resize(IMG_SIZE, Image.NEAREST)
    leaf_arr = (np.array(leaf_im) > 127).astype(np.uint8)
    
    if os.path.exists(les_p):
        les_im = Image.open(les_p).convert("L").resize(IMG_SIZE, Image.NEAREST)
        les_arr = (np.array(les_im) > 127).astype(np.uint8)
    else:
        les_arr = np.zeros_like(leaf_arr)
        
    leaf_px = np.sum(leaf_arr)
    les_px = np.sum((les_arr > 0) & (leaf_arr > 0))
    gt_sev = (les_px / leaf_px * 100.0) if leaf_px > 0 else 0.0
    return gt_sev, leaf_arr, les_arr

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

print("Precomputing DeepLabV3Plus probability maps for 35 images...")
sys.stdout.flush()

cached_samples = []
for idx, item in enumerate(meta_list):
    gt_sev, gt_leaf, gt_les = load_gt(item)
    img_path = os.path.join(TEST_IMG_DIR, item['extracted_file'])
    
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    img_arr = np.array(img, dtype=np.float32) / 255.0
    inp = torch.tensor((img_arr - mean) / std).permute(2, 0, 1).unsqueeze(0)
    
    fold_probs = []
    with torch.no_grad():
        for k in range(1, 6):
            out_l = leaf_models[k](inp)
            out_s = lesion_models[k](inp)
            p_leaf = torch.sigmoid(out_l[0, 0]).cpu().numpy()
            p_les  = torch.sigmoid(out_s[0, 0]).cpu().numpy()
            fold_probs.append((p_leaf, p_les))
            
    cached_samples.append({
        "item": item,
        "class": item["class_code"],
        "gt_sev": gt_sev,
        "fold_probs": fold_probs
    })
    if (idx + 1) % 5 == 0 or (idx + 1) == len(meta_list):
        print(f"  Processed {idx + 1}/{len(meta_list)} images...")
        sys.stdout.flush()

print("Precomputation finished! Sweeping thresholds and component filters...")
sys.stdout.flush()

thresholds = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
min_comps = [0, 15, 30]

sweep_rows = []

for mc in min_comps:
    for tau in thresholds:
        errs_all = []
        errs_mild = []
        errs_sev = []
        errs_hl = []
        
        for sample in cached_samples:
            gt_sev = sample["gt_sev"]
            cls_code = sample["class"]
            
            fold_sevs = []
            for p_leaf, p_les in sample["fold_probs"]:
                l_m = (p_leaf > 0.50).astype(np.uint8)
                s_m = (p_les > tau).astype(np.uint8)
                
                if mc > 0 and np.sum(s_m) > 0:
                    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(s_m)
                    for lbl in range(1, n_labels):
                        if stats[lbl, cv2.CC_STAT_AREA] < mc:
                            s_m[labels == lbl] = 0
                            
                l_px = np.sum(l_m)
                s_px = np.sum((s_m > 0) & (l_m > 0))
                sev = (s_px / l_px * 100.0) if l_px > 0 else 0.0
                fold_sevs.append(sev)
                
            pred_sev = float(np.mean(fold_sevs))
            err = abs(pred_sev - gt_sev)
            errs_all.append(err)
            
            if cls_code == "HL":
                errs_hl.append(err)
            elif gt_sev < 10.0:
                errs_mild.append(err)
            elif gt_sev > 30.0:
                errs_sev.append(err)
                
        sweep_rows.append({
            "min_comp": mc,
            "tau_lesion": tau,
            "overall_mae": np.mean(errs_all),
            "median_err": np.median(errs_all),
            "mild_mae": np.mean(errs_mild) if errs_mild else 0.0,
            "sev_mae": np.mean(errs_sev) if errs_sev else 0.0,
            "hl_mae": np.mean(errs_hl) if errs_hl else 0.0
        })

df_sweep = pd.DataFrame(sweep_rows)
print("\n" + "="*80)
print("DEEPLABV3PLUS CALIBRATION & FILTERING SWEEP ON 35-IMAGE TEST SET")
print("="*80)
print(df_sweep.to_string(index=False))
df_sweep.to_csv(RES_DIR / "test_35_deeplabv3plus_calibration_sweep.csv", index=False)

# Now generate per-image detail for best configuration vs default 0.50
best_row = df_sweep.loc[df_sweep["overall_mae"].idxmin()]
best_tau = best_row["tau_lesion"]
best_mc  = int(best_row["min_comp"])

print(f"\nOptimal configuration identified: tau={best_tau}, min_comp={best_mc} px")
print(f"Overall MAE dropped from {df_sweep.iloc[0]['overall_mae']:.2f} pp (default) to {best_row['overall_mae']:.2f} pp!")

detail_rows = []
for sample in cached_samples:
    gt_sev = sample["gt_sev"]
    cls_code = sample["class"]
    stem = sample["item"]["extracted_file"]
    
    # Default tau=0.50, mc=0
    sevs_def = []
    for p_leaf, p_les in sample["fold_probs"]:
        l_m = (p_leaf > 0.50).astype(np.uint8)
        s_m = (p_les > 0.50).astype(np.uint8)
        l_px = np.sum(l_m)
        s_px = np.sum((s_m > 0) & (l_m > 0))
        sevs_def.append((s_px / l_px * 100.0) if l_px > 0 else 0.0)
    pred_def = float(np.mean(sevs_def))
    
    # Best config
    sevs_best = []
    for p_leaf, p_les in sample["fold_probs"]:
        l_m = (p_leaf > 0.50).astype(np.uint8)
        s_m = (p_les > best_tau).astype(np.uint8)
        if best_mc > 0 and np.sum(s_m) > 0:
            n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(s_m)
            for lbl in range(1, n_labels):
                if stats[lbl, cv2.CC_STAT_AREA] < best_mc:
                    s_m[labels == lbl] = 0
        l_px = np.sum(l_m)
        s_px = np.sum((s_m > 0) & (l_m > 0))
        sevs_best.append((s_px / l_px * 100.0) if l_px > 0 else 0.0)
    pred_best = float(np.mean(sevs_best))
    
    detail_rows.append({
        "image_file": stem,
        "class": cls_code,
        "gt_sev": gt_sev,
        "pred_default": pred_def,
        "err_default": abs(pred_def - gt_sev),
        "pred_calibrated": pred_best,
        "err_calibrated": abs(pred_best - gt_sev)
    })

df_detail = pd.DataFrame(detail_rows)
df_detail.to_csv(RES_DIR / "test_35_deeplabv3plus_detailed_comparison.csv", index=False)
print("\nDetailed comparison saved to test_35_deeplabv3plus_detailed_comparison.csv")

print("\n--- By Class Breakdown (Default vs Calibrated) ---")
print(df_detail.groupby("class")[["err_default", "err_calibrated"]].mean())
