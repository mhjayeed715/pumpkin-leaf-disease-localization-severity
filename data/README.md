# Dataset Documentation

## Source dataset

- **Name:** Pumpkin Leaf Diseases Dataset from Bangladesh
- **Publisher:** Tahmid Mir
- **Source:** [Kaggle dataset page](https://www.kaggle.com/datasets/tahmidmir/pumpkin-leaf-diseases-dataset-from-bangladesh)
- **Size:** 2,000 field images across five balanced classes (400 images per class): Bacterial Leaf Spot (BLS), Downy Mildew (DM), Healthy Leaf (HL), Mosaic Disease (MD), and Powdery Mildew (PM).

The full source dataset is not mirrored by this repository. Follow Kaggle's current access and reuse terms. To download with the Kaggle CLI, configure credentials outside the repository and run:

```bash
kaggle datasets download -d tahmidmir/pumpkin-leaf-diseases-dataset-from-bangladesh --unzip -p data/raw
```

Do not commit Kaggle credentials or private keys. Some notebooks use environment-specific paths; update their dataset-root settings to match the download location.

## Audits, annotations, and cohorts

- **Canopy audit:** 200 images (40 per class), with 84.0% containing more than one leaf. The completed audit is in `dataset_audit_sheet_200_completed.xlsx`; the original scoring sheet is `dataset_audit_sheet_200.xlsx`.
- **Duplicate hygiene:** The thesis reports 1,970 perceptual-hash clusters from the source corpus, eight twin/conflict frames quarantined, and a 1,882-image zero-overlap pool for the leakage-controlled experiments. These are reported cohort counts; do not infer split membership from the counts alone.
- **Ground truth:** 200 focal-leaf bounding boxes and 285 pixel-mask annotations across the study phases. Mask layers represent the target leaf, lesions, and physical holes. LabelMe exports are stored under `annotations/`.
- **Evaluation cohorts:** Five-fold segmentation cross-validation, independent Test-35, and blinded prospective Prosp-50. Keep held-out IDs out of training and calibration.

## Split manifests and related files

The tracked manifests under `data/splits/` include:

- `cv5_segmentation_splits.json` — five-fold segmentation assignments.
- `pilot_100_manifest.csv` and `pilot_100_severity_annotations.csv` — pilot cohort and severity annotations.
- `independent_test_35.txt` and `independent_test_35_metadata.json` — independent Test-35 identifiers and metadata.
- `clean_resnet50_excluded_35.json` and `split_801010_clean_excl35_seed42.json` — classifier split definitions.

Use the manifests and the relevant notebook together; do not create new random splits when reproducing reported evaluations.

## Severity definitions

Standard severity is the percentage of target-leaf pixels labeled as lesion. The hole-corrected score removes physical holes from the leaf-area denominator:

$$
S_{\mathrm{std}} =
\frac{|M_{\mathrm{lesion}} \cap M_{\mathrm{leaf}}|}
{|M_{\mathrm{leaf}}|}\times 100\%, \qquad
S_{\mathrm{net}} =
\frac{|M_{\mathrm{lesion}} \cap M_{\mathrm{leaf}}|}
{|M_{\mathrm{leaf}}|-|M_{\mathrm{hole}}|}\times 100\%.
$$

Refer to the final manuscript and thesis in [`../docs/`](../docs/) for annotation protocol, cohort construction, and evaluation details.
