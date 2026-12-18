"""
evaluate_clean_resnet50_local.py
================================
Recomputes held-out N=35 Pipeline D (Grad-CAM) and +/-Gate (H3, H4) metrics locally
once `best_resnet50_clean_excl35.pth` is downloaded from Google Drive after running
`pumpkin_resnet50_clean_retrain.ipynb` on Colab T4.
"""
import pathlib
import torch

import os, csv, json, math, random, pathlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models as tv_models
from PIL import Image
from scipy import stats
from sklearn.metrics import r2_score

CLASSES_5 = ["BLS", "DM", "HL", "MD", "PM"]
HL_IDX = 2
IMG_SIZE = (512, 384)  # (H, W) matching evaluate_test_35_pipelines.py
TAU_GATE = 0.85

def otsu_threshold_np(vals_1d):
    try:
        import cv2
        arr = np.uint8(vals_1d).reshape(-1, 1)
        t_val, _ = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return float(t_val)
    except Exception:
        hist, _ = np.histogram(vals_1d, bins=256, range=(0, 256))
        total = len(vals_1d)
        sum_total = float(np.dot(np.arange(256), hist))
        sum_back, weight_back = 0.0, 0
        max_var, best_thresh = 0.0, 128.0
        for i in range(256):
            weight_back += int(hist[i])
            if weight_back == 0:
                continue
            weight_fore = total - weight_back
            if weight_fore == 0:
                break
            sum_back += i * float(hist[i])
            m_back = sum_back / weight_back
            m_fore = (sum_total - sum_back) / weight_fore
            var_between = weight_back * weight_fore * ((m_back - m_fore) ** 2)
            if var_between > max_var:
                max_var = var_between
                best_thresh = float(i)
        return best_thresh

def classify_and_gradcam(resnet_model, img_path, device):
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inp = tfm(img).unsqueeze(0).to(device)

    activations, gradients = [], []
    def fwd_hook(mod, inp_t, out_t):
        activations.append(out_t)
    def bwd_hook(mod, grad_inp, grad_out):
        gradients.append(grad_out[0])

    h_fwd = resnet_model.layer4.register_forward_hook(fwd_hook)
    h_bwd = resnet_model.layer4.register_full_backward_hook(bwd_hook)

    logits = resnet_model(inp)
    probs = F.softmax(logits, dim=1)[0]
    pred_cls = int(probs.argmax().item())
    hl_prob = float(probs[HL_IDX].item())
    top_prob = float(probs[pred_cls].item())

    target_cls = pred_cls
    if target_cls == HL_IDX:
        sub_logits = logits[0].clone()
        sub_logits[HL_IDX] = -1e9
        target_cls = int(sub_logits.argmax().item())

    resnet_model.zero_grad()
    logits[0, target_cls].backward()
    h_fwd.remove()
    h_bwd.remove()

    act = activations[0].detach()
    grad = gradients[0].detach()
    weights = torch.mean(grad, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * act, dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=IMG_SIZE, mode="bilinear", align_corners=False)
    cam_arr = cam[0, 0].cpu().numpy()
    c_min, c_max = cam_arr.min(), cam_arr.max()
    cam_norm = (cam_arr - c_min) / (c_max - c_min) if c_max > c_min else np.zeros_like(cam_arr)
    return cam_norm, pred_cls, top_prob, hl_prob

def run_clean_test35_eval(ckpt_path, bundle_root, out_dir, device="cpu"):
    bundle_root = pathlib.Path(bundle_root)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = tv_models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES_5))
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=False))
    model = model.to(device).eval()

    gt_df = pd.read_csv(bundle_root / "test_gt_masks.csv")
    master_df = pd.read_csv(bundle_root / "test_35_results" / "test_35_evaluation_master_updated.csv")

    per_img_cls = {}
    per_img_d_raw = {}
    per_img_d_gat = {}
    pred_records = []

    for _, row in gt_df.iterrows():
        img_id = row["image_id"]
        cls_code = row["class"]
        img_path = bundle_root / "test_35_images" / f"{img_id}.jpg"
        leaf_mask_p = bundle_root / "test_35_annotations" / f"{img_id}_leaf.png"
        assert img_path.exists(), f"Missing {img_path}"
        assert leaf_mask_p.exists(), f"Missing {leaf_mask_p}"

        cam_norm, pred_cls, top_prob, hl_prob = classify_and_gradcam(model, str(img_path), device)
        lm = Image.open(leaf_mask_p).convert("L").resize((IMG_SIZE[1], IMG_SIZE[0]))
        leaf_arr = (np.array(lm) > 127).astype(np.uint8)
        leaf_px = int(np.sum(leaf_arr))
        leaf_cam_vals = cam_norm[leaf_arr > 0]
        if leaf_px == 0 or len(leaf_cam_vals) == 0 or np.all(leaf_cam_vals == 0):
            sev_d_raw = 0.0
            roi_d = "zero_leaf_activation" if leaf_px > 0 else "no_leaf_found"
        else:
            scaled_vals = np.uint8(leaf_cam_vals * 255)
            t_val = otsu_threshold_np(scaled_vals)
            lesion_arr = np.zeros_like(leaf_arr)
            lesion_arr[leaf_arr > 0] = (scaled_vals >= t_val).astype(np.uint8)
            sev_d_raw = (float(np.sum(lesion_arr)) / float(leaf_px)) * 100.0
            roi_d = "heatmap_otsu"

        gate_on = (hl_prob >= TAU_GATE)
        sev_d_gat = 0.0 if gate_on else sev_d_raw
        per_img_cls[img_id] = (pred_cls, hl_prob, gate_on)
        per_img_d_raw[img_id] = (sev_d_raw, roi_d)
        per_img_d_gat[img_id] = (sev_d_gat, "gate_suppressed" if gate_on else roi_d)

        pred_records.append({
            "image_id": img_id,
            "true_class": cls_code,
            "pred_class": CLASSES_5[pred_cls],
            "correct": (CLASSES_5[pred_cls] == cls_code),
            "hl_prob": round(hl_prob, 6),
            "gate_triggered": gate_on,
            "d_raw_pred": round(sev_d_raw, 4),
            "d_gated_pred": round(sev_d_gat, 4),
        })

    df_preds = pd.DataFrame(pred_records)
    df_preds.to_csv(out_dir / "clean_resnet50_test35_predictions.csv", index=False)
    acc35 = df_preds["correct"].mean()
    hl_gated_n = df_preds[df_preds["true_class"] == "HL"]["gate_triggered"].sum()
    nonhl_gated_n = df_preds[df_preds["true_class"] != "HL"]["gate_triggered"].sum()
    print(f"Clean ResNet-50 out-of-sample on N=35 -> Acc: {acc35:.4f} ({int(df_preds['correct'].sum())}/35) | "
          f"Gate triggered: HL={hl_gated_n}/7, Non-HL={nonhl_gated_n}/28")

    # Rebuild updated master rows from verified A_raw, B_raw, C_raw + clean ResNet-50
    raw_lookup = {}
    for _, r in master_df[master_df["pipeline"].isin(["A_raw", "B_raw", "C_raw"])].iterrows():
        raw_lookup[(r["image_id"], int(r["fold"]), r["pipeline"])] = (
            float(r["sev_pred"]), str(r["roi_info"]), float(r["sev_gt_updated"])
        )

    new_rows = []
    for _, r in master_df.iterrows():
        img_id = r["image_id"]
        cls_code = r["class"]
        fold_k = int(r["fold"])
        pipe = r["pipeline"]
        y_gt_exact = float(r["sev_gt_updated"])
        y_gt_disp = float(r["sev_gt"])
        _, hl_prob, gate_on = per_img_cls[img_id]

        if pipe in ("A_raw", "B_raw", "C_raw"):
            sev_pred, roi_info = float(r["sev_pred"]), str(r["roi_info"])
        elif pipe in ("A_gated", "B_gated", "C_gated"):
            base_p = pipe.replace("_gated", "_raw")
            base_sev, base_roi, _ = raw_lookup[(img_id, fold_k, base_p)]
            sev_pred = 0.0 if gate_on else base_sev
            roi_info = "gate_suppressed" if gate_on else base_roi
        elif pipe == "D_raw":
            sev_pred, roi_info = per_img_d_raw[img_id]
        elif pipe == "D_gated":
            sev_pred, roi_info = per_img_d_gat[img_id]
        else:
            continue

        new_rows.append({
            "image_id": img_id,
            "class": cls_code,
            "sev_gt": y_gt_disp,
            "fold": fold_k,
            "pipeline": pipe,
            "sev_pred": round(sev_pred, 4),
            "abs_error": round(abs(sev_pred - y_gt_disp), 4),
            "roi_info": roi_info,
            "sev_gt_updated": y_gt_exact,
            "abs_error_updated": abs(sev_pred - y_gt_exact),
        })

    df_clean = pd.DataFrame(new_rows)
    df_clean.to_csv(out_dir / "test_35_evaluation_master_clean_resnet50.csv", index=False)

    # Fold-averaged prediction summary matching compute_table4_exact.py
    pipelines = ["A_raw", "A_gated", "B_raw", "B_gated", "C_raw", "C_gated", "D_raw", "D_gated"]
    ens_dict, summary_rows = {}, []
    for p in pipelines:
        sub = df_clean[df_clean["pipeline"] == p]
        ens = sub.groupby(["image_id", "class"])[["sev_gt_updated", "sev_pred"]].mean().reset_index()
        ens["abs_err"] = (ens["sev_pred"] - ens["sev_gt_updated"]).abs()
        ens["bias"] = ens["sev_pred"] - ens["sev_gt_updated"]
        ens_dict[p] = ens
        summary_rows.append({
            "pipeline": p,
            "mae_pp": round(float(ens["abs_err"].mean()), 4),
            "sd_pp": round(float(ens["abs_err"].std()), 4),
            "median_pp": round(float(ens["abs_err"].median()), 4),
            "bias_pp": round(float(ens["bias"].mean()), 4),
            "r2": round(float(r2_score(ens["sev_gt_updated"], ens["sev_pred"])), 4),
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "test_35_clean_resnet50_summary.csv", index=False)
    print("\n=== CLEAN RESNET-50 HELD-OUT N=35 SUMMARY ===")
    print(df_sum.to_string(index=False))

    # Wilcoxon + monotonic Holm-Bonferroni (k=4: H1..H4) + 10,000 bootstrap CI
    pairs = [
        ("H1 (B vs A)", "B_raw", "A_raw"),
        ("H2 (B vs C)", "B_raw", "C_raw"),
        ("H3 (B vs D)", "B_raw", "D_raw"),
        ("H4 (B vs B+Gate)", "B_raw", "B_gated"),
    ]
    raw_ps, wil_rows = [], []
    rng = np.random.default_rng(42)
    for label, p1, p2 in pairs:
        x = ens_dict[p1]["abs_err"].values
        y = ens_dict[p2]["abs_err"].values
        diffs = x - y
        w_stat, p_raw = stats.wilcoxon(x, y)
        boots = [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(10000)]
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
        raw_ps.append(float(p_raw))
        wil_rows.append({
            "hypothesis": label,
            "W_statistic": round(float(w_stat), 4),
            "p_raw": float(p_raw),
            "mean_diff_pp": round(float(diffs.mean()), 4),
            "ci95_lo": round(float(ci_lo), 4),
            "ci95_hi": round(float(ci_hi), 4),
        })
    order = np.argsort(raw_ps)
    rmax = 0.0
    holm = [0.0] * 4
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_ps[idx] * (4 - rank))
        rmax = max(rmax, adj)
        holm[idx] = rmax
    for r, hp in zip(wil_rows, holm):
        r["p_holm"] = round(hp, 6)
        r["significant_005"] = (hp < 0.05)

    df_wil = pd.DataFrame(wil_rows)
    df_wil.to_csv(out_dir / "test_35_clean_resnet50_wilcoxon.csv", index=False)
    print("\n=== CLEAN H1-H4 HYPOTHESIS TESTS (MONOTONIC HOLM-BONFERRONI) ===")
    print(df_wil.to_string(index=False))

if __name__ == "__main__":
    BASE = pathlib.Path(r"E:\Users\Downloads\New folder (3)")
    candidates = [
        BASE / "best_resnet50_clean_excl35.pth",
        BASE / "pumpkin_runs" / "clean_excl35" / "best_resnet50_clean_excl35.pth",
    ]
    ckpt = next((c for c in candidates if c.exists()), None)
    assert ckpt is not None, (
        "Could not find best_resnet50_clean_excl35.pth in workspace. "
        "Download it from Google Drive after running pumpkin_resnet50_clean_retrain.ipynb on Colab."
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using checkpoint: {ckpt} on {device}")
    run_clean_test35_eval(ckpt, BASE, BASE / "test_35_results", device=device)
