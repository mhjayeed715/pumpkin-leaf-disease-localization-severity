"""
evaluate_test_35_pipelines.py
Frozen evaluation script for Day 12 — 35-image held-out test set.
Implements Pipelines A, B, C, D across 5 folds with orthogonal confidence gating.

USAGE:
    python evaluate_test_35_pipelines.py

PREREQUISITES:
    1. test_35_annotations/ must be populated with:
         - leaf masks:   test_35_annotations/{image_id}_leaf.png
         - lesion masks: test_35_annotations/{image_id}_lesion.png
       (output of Member 2's manual annotation via LabelMe/Roboflow)
    2. Compile GT masks first:
         python compile_test_masks.py   (creates test_gt_masks.csv)
    3. Run from workspace root (the 'New folder (3)' directory).
    4. Drive checkpoints must be mounted; set DRIVE_ROOT below.

PIPELINE ARCHITECTURE:
    Pipeline A: Direct full-frame DualTaskUNet (Fold k) segmentation
    Pipeline B: YOLO11n (Fold k) → crop ROI → DualTaskUNet (Fold k)
    Pipeline C: Oracle Crop (GT leaf bbox) → DualTaskUNet (Fold k)
    Pipeline D: Heatmap-Derived Severity (ResNet-50 Grad-CAM masked by leaf silhouette)

ORTHOGONAL CONFIDENCE GATING:
    gated: on/off toggle applied to any pipeline (A, B, C, D).
    If classifier HL probability >= TAU_GATE (0.85), predicted lesion mask is zeroed (0.0% severity).

THRESHOLDS (frozen, do not change):
    TAU_DET  = 0.25   detection confidence fallback threshold
    TAU_GATE = 0.85   healthy-leaf suppression gate (ResNet-50 HL prob)

PRIMARY METRIC:  MAE in absolute percentage points (MAPE is BANNED).
    Per-image: e_bar_i = mean_k |y_hat_{i,k} - y_i|  (mean across 5 folds)

STATISTICAL TESTS:
    - Wilcoxon signed-rank on per-image errors (B vs A, B vs C, B vs D, raw vs gated)
    - Bootstrap 95% CI (n=10,000) on mean MAE differences
    - Holm-Bonferroni step-down correction for multiple comparisons

OUTPUTS:
    test_35_evaluation_master.csv    — per-image, per-fold, per-pipeline results
    test_35_pipeline_summary.csv     — mean ± std MAE per pipeline
    test_35_wilcoxon_results.csv     — pairwise Wilcoxon + Holm-Bonferroni
    test_35_bootstrap_ci.csv         — 95% bootstrap CI on mean MAE differences
"""

import os
import csv
import json
import math
import random
import struct
import pathlib
import argparse
import warnings

# ─────────────────────────── CONFIGURATION ───────────────────────────────────

import sys
WORKSPACE   = pathlib.Path(__file__).resolve().parent.parent
if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
DRIVE_ROOT  = pathlib.Path("/content/drive/MyDrive")          # Colab path
RUNS_DIR    = WORKSPACE / "pumpkin_severity_runs"
TEST_IMG    = WORKSPACE / "test_35_images"
TEST_ANN    = WORKSPACE / "test_35_annotations"
GT_CSV      = WORKSPACE / "results" / "test_35" / "test_gt_masks.csv"
OUT_DIR     = WORKSPACE / "results" / "test_35"

TAU_DET     = 0.25   # detection confidence fallback threshold
TAU_GATE    = 0.85   # healthy-leaf suppression gate
N_FOLDS     = 5
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 42
IMG_SIZE    = (512, 384)   # H x W used during segmentation training

CLASSES = ["BLS", "DM", "HL", "MD", "PM"]

# Checkpoint paths (local workspace)
YOLO_CKPTS = {
    k: RUNS_DIR / "yolo11n_cv5" / f"yolo11n_fold{k}.pt"
    for k in range(1, 6)
}
SEG_CKPTS = {
    k: RUNS_DIR / "dualtask_unet_cv5" / f"dualtaskunet_fold{k}.pth"
    for k in range(1, 6)
}
RESNET_CKPT = WORKSPACE / "best_resnet50_clean_excl35.pth"

# ─────────────────────────── UTILITIES ───────────────────────────────────────

def _mask_from_png(path):
    """Load a binary PNG mask as a list-of-lists (H×W uint8).
    Returns None if file does not exist."""
    try:
        from PIL import Image
        import numpy as np
        if not os.path.exists(path):
            return None
        img = Image.open(path).convert("L")
        arr = np.array(img)
        return (arr > 127).astype("uint8").tolist()
    except Exception:
        return None


def get_oracle_bbox_from_mask(mask_path):
    """
    Extract bounding box [x1, y1, x2, y2] from binary ground-truth leaf mask PNG.
    Returns None if file is missing or contains no foreground pixels.
    """
    try:
        from PIL import Image
        import numpy as np
        if not os.path.exists(mask_path):
            return None
        mask = Image.open(mask_path).convert("L")
        arr = np.array(mask)
        indices = np.where(arr > 127)
        if len(indices[0]) == 0:
            return None
        y1, y2 = int(indices[0].min()), int(indices[0].max())
        x1, x2 = int(indices[1].min()), int(indices[1].max())
        return (x1, y1, x2, y2)
    except Exception:
        return None


def otsu_threshold(vals_1d):
    """
    Compute Otsu's threshold for an array of values in [0, 255].
    Works with OpenCV if installed (with mandatory .reshape(-1, 1)),
    or falls back to vectorized pure-NumPy Otsu.
    """
    import numpy as np
    try:
        import cv2
        # Critical fix: reshape 1D array to (-1, 1) to avoid OpenCV assertion failure
        arr = np.uint8(vals_1d).reshape(-1, 1)
        thresh_val, _ = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return float(thresh_val)
    except Exception:
        hist, _ = np.histogram(vals_1d, bins=256, range=(0, 256))
        total = len(vals_1d)
        sum_total = np.dot(np.arange(256), hist)
        sum_back, weight_back = 0.0, 0
        max_var, best_thresh = 0.0, 128.0
        for i in range(256):
            weight_back += hist[i]
            if weight_back == 0:
                continue
            weight_fore = total - weight_back
            if weight_fore == 0:
                break
            sum_back += i * hist[i]
            m_back = sum_back / weight_back
            m_fore = (sum_total - sum_back) / weight_fore
            var_between = weight_back * weight_fore * ((m_back - m_fore) ** 2)
            if var_between > max_var:
                max_var = var_between
                best_thresh = i
        return float(best_thresh)


def dice_score(pred_flat, gt_flat):
    """Binary Dice coefficient from two flat binary lists."""
    tp = sum(p & g for p, g in zip(pred_flat, gt_flat))
    fp = sum(p & (1 - g) for p, g in zip(pred_flat, gt_flat))
    fn = sum((1 - p) & g for p, g in zip(pred_flat, gt_flat))
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 1.0


def severity_from_masks(leaf_mask_flat, lesion_mask_flat):
    """Severity = lesion_px / leaf_px * 100 (absolute %)."""
    if leaf_mask_flat is None or lesion_mask_flat is None:
        return 0.0
    leaf_px   = sum(leaf_mask_flat)
    lesion_px = sum(l & leaf for l, leaf in zip(lesion_mask_flat, leaf_mask_flat))
    if leaf_px == 0:
        return 0.0
    return (lesion_px / leaf_px) * 100.0


def _bootstrap_ci(diffs, n=N_BOOTSTRAP, seed=BOOTSTRAP_SEED, alpha=0.05):
    """Bootstrap percentile CI on mean of diffs."""
    rng = random.Random(seed)
    n_obs = len(diffs)
    if n_obs == 0:
        return 0.0, 0.0
    means = []
    for _ in range(n):
        sample = [diffs[rng.randint(0, n_obs - 1)] for _ in range(n_obs)]
        means.append(sum(sample) / n_obs)
    means.sort()
    lo = means[int(alpha / 2 * n)]
    hi = means[int((1 - alpha / 2) * n)]
    return lo, hi


def wilcoxon_signed_rank(x, y):
    """Two-sided Wilcoxon signed-rank test (pure Python).
    Returns (statistic, p_value_approx).
    Uses normal approximation (valid for n >= 10)."""
    diffs = [a - b for a, b in zip(x, y)]
    nonzero = [(abs(d), d) for d in diffs if d != 0]
    n = len(nonzero)
    if n == 0:
        return 0.0, 1.0
    nonzero.sort(key=lambda t: t[0])
    ranks = []
    i = 0
    while i < n:
        j = i
        while j < n and nonzero[j][0] == nonzero[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks.append(avg_rank)
        i = j
    w_plus  = sum(r for r, (_, d) in zip(ranks, nonzero) if d > 0)
    w_minus = sum(r for r, (_, d) in zip(ranks, nonzero) if d < 0)
    w_stat  = min(w_plus, w_minus)
    mean_w  = n * (n + 1) / 4.0
    std_w   = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if std_w == 0:
        return w_stat, 1.0
    z = (w_stat - mean_w) / std_w
    p = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return w_stat, p


def _norm_cdf(z):
    """Standard normal CDF via math.erfc."""
    return 0.5 * math.erfc(-z / math.sqrt(2))


def holm_bonferroni(p_values):
    """Holm-Bonferroni step-down correction. Returns list of adjusted p-values."""
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [None] * n
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = p * (n - rank)
        adj = min(adj, 1.0)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


# ─────────────────────────── MODEL LOADERS ───────────────────────────────────

def load_yolo(fold_k):
    """Load YOLO11n fold-k detector."""
    from ultralytics import YOLO
    path = str(YOLO_CKPTS[fold_k])
    assert os.path.exists(path), f"YOLO checkpoint missing: {path}"
    model = YOLO(path)
    model.conf = TAU_DET
    return model


def load_dualtask_unet(fold_k):
    """Load DualTaskUNet fold-k segmenter."""
    import torch
    path = str(SEG_CKPTS[fold_k])
    assert os.path.exists(path), f"DualTaskUNet checkpoint missing: {path}"
    try:
        from dualtask_unet import DualTaskUNet
    except ImportError:
        raise ImportError(
            "DualTaskUNet class not found. "
            "Ensure dualtask_unet.py is in your Python path."
        )
    model = DualTaskUNet(in_channels=3, num_classes=2)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model


def load_resnet50():
    """Load ResNet-50 classifier for tau_gate healthy suppression and Grad-CAM."""
    import torch
    import torchvision.models as tv_models
    path = str(RESNET_CKPT)
    assert os.path.exists(path), f"ResNet-50 checkpoint missing: {path}"
    model = tv_models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model


# ─────────────────────────── INFERENCE HELPERS ───────────────────────────────

def segment_image(seg_model, img_path, crop_box=None):
    """
    Run DualTaskUNet on img_path.
    crop_box: (x1, y1, x2, y2) in pixel coords; None = full frame.
    Returns (pred_leaf_mask_flat, pred_lesion_mask_flat) as binary lists.
    """
    import torch
    from torchvision import transforms
    from PIL import Image

    img = Image.open(img_path).convert("RGB")
    if crop_box is not None:
        img = img.crop(crop_box)
    img_resized = img.resize((IMG_SIZE[1], IMG_SIZE[0]))  # (W, H)

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inp = tfm(img_resized).unsqueeze(0)

    with torch.no_grad():
        out_leaf, out_lesion = seg_model(inp)

    leaf_mask   = (torch.sigmoid(out_leaf[0, 0])   > 0.5).cpu().numpy().flatten().tolist()
    lesion_mask = (torch.sigmoid(out_lesion[0, 0]) > 0.5).cpu().numpy().flatten().tolist()
    return [int(v) for v in leaf_mask], [int(v) for v in lesion_mask]


def detect_leaf_box(yolo_model, img_path):
    """
    Run YOLO11n on img_path.
    Returns (x1, y1, x2, y2) of highest-confidence detection,
    or None if no detection exceeds TAU_DET.
    """
    from PIL import Image
    img = Image.open(img_path).convert("RGB")
    W, H = img.size

    results = yolo_model.predict(img_path, conf=TAU_DET, verbose=False)
    if not results or len(results[0].boxes) == 0:
        return None   # Fall back to full-frame

    boxes = results[0].boxes
    best_idx = int(boxes.conf.argmax())
    x1, y1, x2, y2 = boxes.xyxy[best_idx].tolist()
    x1 = max(0, int(x1));  y1 = max(0, int(y1))
    x2 = min(W, int(x2));  y2 = min(H, int(y2))
    return (x1, y1, x2, y2)


def classify_image(resnet_model, img_path):
    """
    Run ResNet-50 on img_path.
    Returns (predicted_class_idx, hl_prob) for tau_gate check.
    HL class index = 2 (BLS=0, DM=1, HL=2, MD=3, PM=4).
    """
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from PIL import Image

    HL_IDX = 2
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inp = tfm(img).unsqueeze(0)
    with torch.no_grad():
        logits = resnet_model(inp)
        probs  = F.softmax(logits, dim=1)[0]
    return int(probs.argmax()), float(probs[HL_IDX])


def compute_gradcam_map(resnet_model, img_path):
    """
    Extract normalized 2D Grad-CAM activation heatmap from ResNet-50 layer4.
    Returns: cam_map_norm (H x W float array in [0, 1]), pred_cls (int), hl_prob (float)
    """
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from PIL import Image
    import numpy as np

    HL_IDX = 2
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inp = tfm(img).unsqueeze(0)

    activations = []
    gradients = []
    def fwd_hook(mod, inp_t, out_t):
        activations.append(out_t)
    def bwd_hook(mod, grad_inp, grad_out):
        gradients.append(grad_out[0])

    h_fwd = resnet_model.layer4.register_forward_hook(fwd_hook)
    h_bwd = resnet_model.layer4.register_full_backward_hook(bwd_hook)

    logits = resnet_model(inp)
    probs  = F.softmax(logits, dim=1)[0]
    pred_cls = int(probs.argmax())
    hl_prob = float(probs[HL_IDX].detach())

    # Target class: if predicted healthy, compute activation w.r.t highest disease class
    target_cls = pred_cls
    if target_cls == HL_IDX:
        sub_logits = logits[0].clone()
        sub_logits[HL_IDX] = -1e9
        target_cls = int(sub_logits.argmax())

    resnet_model.zero_grad()
    logits[0, target_cls].backward()

    h_fwd.remove()
    h_bwd.remove()

    act = activations[0].detach()     # [1, 2048, 7, 7]
    grad = gradients[0].detach()      # [1, 2048, 7, 7]
    weights = torch.mean(grad, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * act, dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=IMG_SIZE, mode="bilinear", align_corners=False)
    cam_arr = cam[0, 0].cpu().numpy()

    cam_min, cam_max = cam_arr.min(), cam_arr.max()
    if cam_max > cam_min:
        cam_norm = (cam_arr - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam_arr)

    return cam_norm, pred_cls, hl_prob


# ─────────────────────────── PIPELINE RUNNERS ────────────────────────────────

def run_pipeline_a(seg_model, img_path, resnet_model=None, gated=False):
    """
    Pipeline A: Direct full-frame DualTaskUNet segmentation.
    gated: if True, applies tau_gate = 0.85 healthy suppression.
    Always returns: (sev, leaf_flat, lesion_flat, status)
    """
    if gated and resnet_model is not None:
        _, hl_prob = classify_image(resnet_model, img_path)
        if hl_prob >= TAU_GATE:
            return 0.0, None, None, "gate_suppressed"

    leaf_flat, lesion_flat = segment_image(seg_model, img_path, crop_box=None)
    sev = severity_from_masks(leaf_flat, lesion_flat)
    return sev, leaf_flat, lesion_flat, "full_frame"


def run_pipeline_b(yolo_model, seg_model, img_path, resnet_model=None, gated=False):
    """
    Pipeline B: YOLO11n detect → crop ROI → DualTaskUNet.
    gated: if True, applies tau_gate = 0.85 healthy suppression.
    Always returns: (sev, leaf_flat, lesion_flat, status)
    """
    if gated and resnet_model is not None:
        _, hl_prob = classify_image(resnet_model, img_path)
        if hl_prob >= TAU_GATE:
            return 0.0, None, None, "gate_suppressed"

    box = detect_leaf_box(yolo_model, img_path)
    roi_used = "detected" if box is not None else "full_frame_fallback"
    leaf_flat, lesion_flat = segment_image(seg_model, img_path, crop_box=box)
    sev = severity_from_masks(leaf_flat, lesion_flat)
    return sev, leaf_flat, lesion_flat, roi_used


def run_pipeline_c(oracle_box, seg_model, img_path, resnet_model=None, gated=False):
    """
    Pipeline C: Oracle Crop (ground-truth leaf bounding box) → DualTaskUNet.
    Isolates segmentation boundary error from detector localization error.
    gated: if True, applies tau_gate = 0.85 healthy suppression.
    Always returns: (sev, leaf_flat, lesion_flat, status)
    """
    if gated and resnet_model is not None:
        _, hl_prob = classify_image(resnet_model, img_path)
        if hl_prob >= TAU_GATE:
            return 0.0, None, None, "gate_suppressed"

    roi_used = "oracle_gt" if oracle_box is not None else "full_frame_fallback"
    leaf_flat, lesion_flat = segment_image(seg_model, img_path, crop_box=oracle_box)
    sev = severity_from_masks(leaf_flat, lesion_flat)
    return sev, leaf_flat, lesion_flat, roi_used


def run_pipeline_d(resnet_model, seg_model, img_path, leaf_mask_path=None, gated=False):
    """
    Pipeline D: Heatmap-Derived Severity Estimation (Weakly Supervised Baseline).
    ResNet-50 Grad-CAM masked by leaf silhouette + Otsu thresholding.
    gated: if True, applies tau_gate = 0.85 healthy suppression.
    Always returns: (sev, leaf_flat, lesion_flat, status)
    """
    import numpy as np
    cam_norm, pred_cls, hl_prob = compute_gradcam_map(resnet_model, img_path)

    # Gating check
    if gated and hl_prob >= TAU_GATE:
        return 0.0, None, None, "gate_suppressed"

    # Obtain leaf mask: from seg_model or GT path
    if leaf_mask_path and os.path.exists(leaf_mask_path):
        from PIL import Image
        lm = Image.open(leaf_mask_path).convert("L").resize((IMG_SIZE[1], IMG_SIZE[0]))
        leaf_arr = (np.array(lm) > 127).astype(np.uint8)
        leaf_flat = leaf_arr.flatten().tolist()
    else:
        leaf_flat, _ = segment_image(seg_model, img_path, crop_box=None)
        leaf_arr = np.array(leaf_flat, dtype=np.uint8).reshape(IMG_SIZE)

    leaf_px = int(np.sum(leaf_arr))
    if leaf_px == 0:
        return 0.0, leaf_flat, [0] * len(leaf_flat), "no_leaf_found"

    # Mask CAM to intra-leaf region
    leaf_cam_vals = cam_norm[leaf_arr > 0]
    if len(leaf_cam_vals) == 0 or np.all(leaf_cam_vals == 0):
        return 0.0, leaf_flat, [0] * len(leaf_flat), "zero_leaf_activation"

    # Adaptive Otsu thresholding on intra-leaf activations
    scaled_vals = np.uint8(leaf_cam_vals * 255)
    thresh_val = otsu_threshold(scaled_vals)

    # Derive binary lesion mask
    lesion_arr = np.zeros_like(leaf_arr)
    lesion_arr[leaf_arr > 0] = (scaled_vals >= thresh_val).astype(np.uint8)
    lesion_flat = lesion_arr.flatten().tolist()

    sev = (float(np.sum(lesion_arr)) / float(leaf_px)) * 100.0
    return sev, leaf_flat, lesion_flat, "heatmap_otsu"


# ─────────────────────────── GT LOADER ───────────────────────────────────────

def load_gt_masks(gt_csv_path):
    """
    Load ground-truth from test_gt_masks.csv.
    Returns dict: image_id -> {sev_gt, leaf_mask_path, lesion_mask_path, class}
    """
    gt = {}
    with open(gt_csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            img_id = row["image_id"]
            gt[img_id] = {
                "class":            row["class"],
                "sev_gt":           float(row["severity_gt"]),
                "leaf_mask_path":   TEST_ANN / f"{img_id}_leaf.png",
                "lesion_mask_path": TEST_ANN / f"{img_id}_lesion.png",
            }
    return gt


# ─────────────────────────── MAIN EVALUATION ─────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    assert GT_CSV.exists(), f"GT CSV not found: {GT_CSV}. Run compile_test_masks.py first."
    assert TEST_IMG.exists(), f"Test image dir not found: {TEST_IMG}"
    assert TEST_ANN.exists(), f"Test annotation dir not found: {TEST_ANN}"

    gt_data = load_gt_masks(GT_CSV)
    img_ids = sorted(gt_data.keys())
    assert len(img_ids) == 35, f"Expected 35 test images, found {len(img_ids)}"

    print("Loading ResNet-50 (Classifier, Gating & Grad-CAM)...")
    resnet = load_resnet50()

    # Precompute oracle bounding boxes for Pipeline C
    oracle_boxes = {}
    for img_id in img_ids:
        oracle_boxes[img_id] = get_oracle_bbox_from_mask(str(gt_data[img_id]["leaf_mask_path"]))

    master_rows = []

    for fold_k in range(1, N_FOLDS + 1):
        print(f"\n{'='*60}")
        print(f"FOLD {fold_k} / {N_FOLDS}")
        print(f"{'='*60}")

        print(f"  Loading YOLO11n fold {fold_k}...")
        yolo = load_yolo(fold_k)
        print(f"  Loading DualTaskUNet fold {fold_k}...")
        seg  = load_dualtask_unet(fold_k)

        for img_id in img_ids:
            gt    = gt_data[img_id]
            y_gt  = gt["sev_gt"]
            cls   = gt["class"]
            img_path = TEST_IMG / f"{img_id}.jpg"
            if not img_path.exists():
                img_path = TEST_IMG / f"{img_id}.JPG"
            assert img_path.exists(), f"Test image not found: {img_path}"

            # 1. Pipeline A (Direct Full-Frame)
            sev_a_raw, _, _, roi_a_raw = run_pipeline_a(seg, str(img_path), resnet, gated=False)
            sev_a_gat, _, _, roi_a_gat = run_pipeline_a(seg, str(img_path), resnet, gated=True)

            # 2. Pipeline B (Detector-Cropped)
            sev_b_raw, _, _, roi_b_raw = run_pipeline_b(yolo, seg, str(img_path), resnet, gated=False)
            sev_b_gat, _, _, roi_b_gat = run_pipeline_b(yolo, seg, str(img_path), resnet, gated=True)

            # 3. Pipeline C (Oracle-Cropped)
            obox = oracle_boxes[img_id]
            sev_c_raw, _, _, roi_c_raw = run_pipeline_c(obox, seg, str(img_path), resnet, gated=False)
            sev_c_gat, _, _, roi_c_gat = run_pipeline_c(obox, seg, str(img_path), resnet, gated=True)

            # 4. Pipeline D (Heatmap-Derived Severity)
            sev_d_raw, _, _, roi_d_raw = run_pipeline_d(resnet, seg, str(img_path), str(gt["leaf_mask_path"]), gated=False)
            sev_d_gat, _, _, roi_d_gat = run_pipeline_d(resnet, seg, str(img_path), str(gt["leaf_mask_path"]), gated=True)

            pipe_results = [
                ("A_raw", sev_a_raw, roi_a_raw),
                ("A_gated", sev_a_gat, roi_a_gat),
                ("B_raw", sev_b_raw, roi_b_raw),
                ("B_gated", sev_b_gat, roi_b_gat),
                ("C_raw", sev_c_raw, roi_c_raw),
                ("C_gated", sev_c_gat, roi_c_gat),
                ("D_raw", sev_d_raw, roi_d_raw),
                ("D_gated", sev_d_gat, roi_d_gat),
            ]

            for pname, p_sev, p_roi in pipe_results:
                p_err = abs(p_sev - y_gt)
                master_rows.append({
                    "image_id": img_id, "class": cls, "sev_gt": y_gt,
                    "fold": fold_k, "pipeline": pname,
                    "sev_pred": round(p_sev, 4), "abs_error": round(p_err, 4),
                    "roi_info": p_roi,
                })

            print(f"  [{fold_k}] {img_id} ({cls}) | GT={y_gt:.1f}% | "
                  f"A_gat={sev_a_gat:.1f}%  B_gat={sev_b_gat:.1f}%  C_gat={sev_c_gat:.1f}%  D_gat={sev_d_gat:.1f}%")

    # ── Write master CSV ──────────────────────────────────────────────────────
    master_path = OUT_DIR / "test_35_evaluation_master.csv"
    with open(master_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "image_id", "class", "sev_gt", "fold", "pipeline",
            "sev_pred", "abs_error", "roi_info",
        ])
        writer.writeheader()
        writer.writerows(master_rows)
    print(f"\nMaster CSV written: {master_path}  ({len(master_rows)} rows)")

    # ── Compute per-image mean error across folds ─────────────────────────────
    from collections import defaultdict
    errors = defaultdict(lambda: defaultdict(list))
    for row in master_rows:
        errors[row["pipeline"]][row["image_id"]].append(row["abs_error"])

    all_pipelines = ["A_raw", "A_gated", "B_raw", "B_gated", "C_raw", "C_gated", "D_raw", "D_gated"]
    per_img = {}
    for pipe in all_pipelines:
        per_img[pipe] = {
            img_id: sum(errs) / len(errs)
            for img_id, errs in errors[pipe].items()
        }

    # ── Summary table ─────────────────────────────────────────────────────────
    summary_rows = []
    print(f"\n{'='*60}\nPIPELINE SUMMARY (35 TEST IMAGES, 5 FOLDS)\n{'='*60}")
    for pipe in all_pipelines:
        vals = list(per_img[pipe].values())
        n    = len(vals)
        mean = sum(vals) / n
        std  = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
        summary_rows.append({
            "pipeline":    pipe,
            "n_images":    n,
            "mean_mae_pp": round(mean, 4),
            "std_mae_pp":  round(std, 4),
        })
        print(f"{pipe:<12}: MAE = {mean:6.4f} ± {std:6.4f} pp")

    summary_path = OUT_DIR / "test_35_pipeline_summary.csv"
    with open(summary_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "pipeline", "n_images", "mean_mae_pp", "std_mae_pp"
        ])
        writer.writeheader()
        writer.writerows(summary_rows)

    # ── Wilcoxon pairwise + Holm-Bonferroni ───────────────────────────────────
    pairs = [
        ("B_gated", "A_gated"),   # Primary: Detector Crop vs Direct Full-Frame
        ("B_gated", "C_gated"),   # Detector Crop vs Oracle Upper Bound
        ("B_gated", "D_gated"),   # DualTaskUNet vs Weakly Supervised Heatmap
        ("B_raw",   "B_gated"),   # Effect of Gating on Pipeline B
        ("A_raw",   "A_gated"),   # Effect of Gating on Pipeline A
        ("D_raw",   "D_gated"),   # Effect of Gating on Heatmap Pipeline D
    ]
    raw_p = []
    wilcoxon_rows = []
    for p1, p2 in pairs:
        x = [per_img[p1][img_id] for img_id in img_ids]
        y = [per_img[p2][img_id] for img_id in img_ids]
        stat, pval = wilcoxon_signed_rank(x, y)
        diffs = [a - b for a, b in zip(x, y)]
        mean_diff = sum(diffs) / len(diffs)
        ci_lo, ci_hi = _bootstrap_ci(diffs)
        raw_p.append(pval)
        wilcoxon_rows.append({
            "comparison":    f"{p1} vs {p2}",
            "W_statistic":   round(stat, 4),
            "p_raw":         round(pval, 6),
            "mean_diff_pp":  round(mean_diff, 4),
            "ci95_lo":       round(ci_lo, 4),
            "ci95_hi":       round(ci_hi, 4),
        })

    adj_p = holm_bonferroni(raw_p)
    for row, ap in zip(wilcoxon_rows, adj_p):
        row["p_holm_bonferroni"] = round(ap, 6)
        row["significant_005"]   = "YES" if ap < 0.05 else "NO"

    wilcoxon_path = OUT_DIR / "test_35_wilcoxon_results.csv"
    with open(wilcoxon_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "comparison", "W_statistic", "p_raw", "p_holm_bonferroni",
            "significant_005", "mean_diff_pp", "ci95_lo", "ci95_hi",
        ])
        writer.writeheader()
        writer.writerows(wilcoxon_rows)

    print(f"\nWilcoxon results: {wilcoxon_path}")
    print(f"Summary CSV:      {summary_path}")
    print("\n✓ Day 12 evaluation complete.")
    print("  Copy test_35_results/ to Drive and cite in Chapter 6.")


if __name__ == "__main__":
    main()
