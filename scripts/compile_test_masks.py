"""
compile_test_masks.py
Compile Member 2's manual annotations into test_gt_masks.csv.

Run this ONCE before evaluate_test_35_pipelines.py.

Expected annotation layout (LabelMe JSON or PNG masks):
    test_35_annotations/{image_id}_leaf.png    — binary leaf mask
    test_35_annotations/{image_id}_lesion.png  — binary lesion mask

Output (test_gt_masks.csv):
    image_id, class, severity_gt

Severity is computed as:
    lesion_px_inside_leaf / leaf_px * 100   (absolute percentage points)

NOTES:
  - 35 test images: 7 per class (BLS, DM, HL, MD, PM)
  - image_id encodes class prefix (e.g. BLS_0001)
  - HL images should produce severity_gt = 0.00 (healthy leaves)
"""

import os
import csv
import pathlib

WORKSPACE = pathlib.Path(__file__).resolve().parent.parent
TEST_ANN  = WORKSPACE / "test_35_annotations"
TEST_IMG  = WORKSPACE / "test_35_images"
OUT_CSV   = WORKSPACE / "results" / "test_35" / "test_gt_masks.csv"

CLASSES = ["BLS", "DM", "HL", "MD", "PM"]


def load_binary_mask(path):
    """Load PNG as flat binary list via PIL. Returns (flat_list, width, height)."""
    try:
        from PIL import Image
        import numpy as np
        img = Image.open(path).convert("L")
        arr = (np.array(img) > 127).astype("uint8")
        return arr.flatten().tolist(), img.width, img.height
    except ImportError:
        raise RuntimeError("Pillow required: pip install Pillow")


def severity_from_flat(leaf_flat, lesion_flat):
    leaf_px   = sum(leaf_flat)
    lesion_px = sum(l & lf for l, lf in zip(lesion_flat, leaf_flat))
    if leaf_px == 0:
        return 0.0
    return lesion_px / leaf_px * 100.0


def main():
    # Discover all image IDs from test_35_images/
    img_ids = []
    for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG"):
        for p in TEST_IMG.glob(ext):
            img_ids.append(p.stem)
    img_ids = sorted(set(img_ids))

    if len(img_ids) == 0:
        raise RuntimeError(f"No images found in {TEST_IMG}")
    print(f"Found {len(img_ids)} test images.")

    rows = []
    missing_ann = []

    for img_id in img_ids:
        # Determine class from prefix
        cls = None
        for c in CLASSES:
            if img_id.upper().startswith(c):
                cls = c
                break
        if cls is None:
            print(f"  WARNING: Cannot determine class for {img_id} — skipping.")
            continue

        leaf_path   = TEST_ANN / f"{img_id}_leaf.png"
        lesion_path = TEST_ANN / f"{img_id}_lesion.png"

        if not leaf_path.exists() or not lesion_path.exists():
            missing_ann.append(img_id)
            print(f"  MISSING annotation: {img_id}")
            continue

        leaf_flat, W, H     = load_binary_mask(leaf_path)
        lesion_flat, _, _   = load_binary_mask(lesion_path)
        sev = severity_from_flat(leaf_flat, lesion_flat)

        rows.append({
            "image_id":    img_id,
            "class":       cls,
            "severity_gt": round(sev, 4),
            "leaf_px":     sum(leaf_flat),
            "lesion_px":   sum(l & lf for l, lf in zip(lesion_flat, leaf_flat)),
            "width":       W,
            "height":      H,
        })
        print(f"  {img_id} ({cls}): severity_gt = {sev:.4f}%")

    if missing_ann:
        print(f"\nWARNING: {len(missing_ann)} images are missing annotations:")
        for m in missing_ann:
            print(f"  {m}")
        print("Re-run after Member 2 completes all annotations.")

    # Write GT CSV
    with open(OUT_CSV, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "image_id", "class", "severity_gt", "leaf_px", "lesion_px",
            "width", "height",
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\ntest_gt_masks.csv written: {OUT_CSV}")
    print(f"Total GT rows: {len(rows)}  |  Missing: {len(missing_ann)}")

    # Sanity check: HL images should have severity_gt near 0
    hl_rows = [r for r in rows if r["class"] == "HL"]
    for r in hl_rows:
        if r["severity_gt"] > 2.0:
            print(f"  WARNING: HL image {r['image_id']} has severity_gt = {r['severity_gt']:.2f}% "
                  f"(expected approx 0%). Check annotation.")

    # Class distribution
    from collections import Counter
    dist = Counter(r["class"] for r in rows)
    print("\nClass distribution in GT:")
    for c in CLASSES:
        print(f"  {c}: {dist.get(c, 0)} images")


if __name__ == "__main__":
    main()
