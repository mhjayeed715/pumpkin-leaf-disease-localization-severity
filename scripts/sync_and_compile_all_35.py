import os
import json
import zipfile
import pathlib
import numpy as np
from PIL import Image, ImageDraw

WORKSPACE = pathlib.Path(__file__).resolve().parent.parent
LABELME_DIR = WORKSPACE / "test_35_labelme_review"
ZIP_PATH = WORKSPACE / "test_35_images_annotation.zip"
OUT_ANN = WORKSPACE / "test_35_annotations"
IMG_DIR = WORKSPACE / "test_35_images"

print("=== 1. SYNCING test_35_images_annotation.zip WITH test_35_labelme_review/ ===")
all_json_files = sorted(LABELME_DIR.glob("*.json"))
assert len(all_json_files) == 35, f"Expected 35 JSONs, found {len(all_json_files)}"

# Create a clean updated zip
temp_zip = WORKSPACE / "test_35_images_annotation_updated.zip"
with zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for jf in all_json_files:
        arcname = f"test_35_images_annotation/{jf.name}"
        zout.write(jf, arcname=arcname)
        
os.replace(temp_zip, ZIP_PATH)
print(f"Updated {ZIP_PATH} with all 35 reviewed JSON files.")

print("\n=== 2. RENDERING EXACT MASKS FOR ALL 35 IMAGES ===")
OUT_ANN.mkdir(exist_ok=True)

for jf in all_json_files:
    stem = jf.stem
    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    h = data.get("imageHeight")
    w = data.get("imageWidth")
    
    if not h or not w:
        for ext in [".jpg", ".JPG", ".png", ".jpeg"]:
            p = IMG_DIR / f"{stem}{ext}"
            if p.exists():
                with Image.open(p) as im:
                    w, h = im.size
                break

    leaf_mask   = Image.new("L", (w, h), 0)
    hole_mask   = Image.new("L", (w, h), 0)
    lesion_mask = Image.new("L", (w, h), 0)

    draw_leaf   = ImageDraw.Draw(leaf_mask)
    draw_hole   = ImageDraw.Draw(hole_mask)
    draw_lesion = ImageDraw.Draw(lesion_mask)

    shapes = data.get("shapes", [])
    has_leaf, has_hole, has_lesion = False, False, False

    for s in shapes:
        lbl = s.get("label", "").lower().strip()
        pts = [tuple(p) for p in s.get("points", [])]
        if len(pts) < 3:
            continue
        if lbl == "leaf":
            draw_leaf.polygon(pts, fill=255)
            has_leaf = True
        elif lbl == "hole":
            draw_hole.polygon(pts, fill=255)
            has_hole = True
        elif lbl == "lesion":
            draw_lesion.polygon(pts, fill=255)
            has_lesion = True

    leaf_arr = np.array(leaf_mask)
    hole_arr = np.array(hole_mask)
    lesion_arr = np.array(lesion_mask)

    if has_hole:
        leaf_arr[hole_arr > 127] = 0

    # Lesions strictly inside leaf
    lesion_arr[leaf_arr == 0] = 0

    Image.fromarray(leaf_arr).save(OUT_ANN / f"{stem}_leaf.png")
    Image.fromarray(lesion_arr).save(OUT_ANN / f"{stem}_lesion.png")
    if has_hole:
        Image.fromarray(hole_arr).save(OUT_ANN / f"{stem}_hole.png")

    leaf_px = int(np.sum(leaf_arr > 0))
    les_px = int(np.sum(lesion_arr > 0))
    sev = les_px / leaf_px * 100 if leaf_px > 0 else 0
    print(f"  {stem[:35]}: leaf={leaf_px:,}, lesion={les_px:,}, sev={sev:.2f}%")

print("\nALL 35 MASKS CONVERTED AND SYNCHRONIZED SUCCESSFULLY!")
