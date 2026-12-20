# Lesion-Centric Pumpkin Leaf Disease Assessment

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Research code and data artifacts for **"Lesion-Centric Multi-Task Learning for Automated Localization, Segmentation, and Severity Assessment of Pumpkin Leaf Diseases."** The project evaluates a leakage-controlled pipeline for target-leaf localization, pixel-level lesion segmentation, and continuous disease-severity estimation in open-field pumpkin images.

The final thesis, its LaTeX source, the defense slides, and availability notes are indexed in [`docs/README.md`](docs/README.md). The research manuscript is not currently stored in this repository; its planned venue and submission status are documented there.

## Dataset and evaluation at a glance

- **Source:** [Pumpkin Leaf Diseases Dataset from Bangladesh (Kaggle)](https://www.kaggle.com/datasets/tahmidmir/pumpkin-leaf-diseases-dataset-from-bangladesh), 2,000 images across five disease/healthy classes.
- A structured 200-image canopy audit found multiple leaves in **84.0%** of audited frames.
- Perceptual-hash cleaning identified **1,970 clusters**; eight twin/conflict frames were quarantined, and the thesis reports a **1,882-image zero-overlap pool** for leakage-controlled experiments.
- The project ground truth comprises **200 focal-leaf boxes** and **285 pixel-mask annotations** covering leaf, lesion, and physical-hole regions.
- Evaluation includes five-fold cross-validation, an independent **Test-35** set, and a blinded prospective **Prosp-50** set.

See [`data/README.md`](data/README.md) for cohort details, data access, and split-manifest locations. The repository is not a mirror of the full Kaggle image dataset; download the original data under Kaggle's current terms.

## Methodology

1. **Audit, clean, and annotate:** Audit natural canopy clutter, group perceptual duplicates before splitting, and prepare LabelMe annotations and focal-leaf boxes. The two-phase annotation work scales the pilot masks to the Combined-200 cohort, with separate held-out sets.
2. **Localize, gate, and segment:** A YOLO11n detector finds the target leaf in the full frame. A cluster-clean ResNet-50 healthy-leaf gate uses threshold `0.85`. The detected region is padded and resized/letterboxed for segmentation. The study compares DualTask U-Net, Two-Stage U-Net, LinkNet-ResNet18, and DeepLabV3+ with a MobileNetV2 encoder, including matched-resolution and mask-scaling experiments.
3. **Estimate and validate severity:** Leaf and lesion masks produce continuous severity estimates. Five-fold out-of-fold calibration is evaluated against Test-35 and the blinded Prosp-50 cohort; analyses include absolute error, agreement, ordinal grading, and paired statistical comparisons.

### System architecture

![Three-step methodology](docs/figures/methodology_workflow.jpeg)

![End-to-end system architecture](docs/figures/system_architecture.png)

The standard area score is the lesion area inside the target leaf divided by the target-leaf area. The hole-corrected score excludes physical perforations from the denominator:

$$
S_{\mathrm{std}} =
\frac{|M_{\mathrm{lesion}} \cap M_{\mathrm{leaf}}|}
{|M_{\mathrm{leaf}}|}\times 100\%, \qquad
S_{\mathrm{net}} =
\frac{|M_{\mathrm{lesion}} \cap M_{\mathrm{leaf}}|}
{|M_{\mathrm{leaf}}|-|M_{\mathrm{hole}}|}\times 100\%.
$$

### Reported results

The final thesis and manuscript report:

- YOLO11n_200 detection at **0.9999 mAP@0.50**, **0.9443 box IoU** on blind prospective evaluation, and 35.3 ms per frame in the reported setup; Test-35 box IoU is **0.953**.
- On Prosp-50, the Combined-200 DeepLabV3+ pipeline achieved **15.45 percentage-point MAE**, \(R^2=0.711\), Spearman \(\rho=0.888\), and weighted \(\kappa=0.811\).
- The reported Grad-CAM severity baseline had **33.02 pp MAE**; the paired comparison favored supervised segmentation by 17.57 pp.

These are study-specific results, not guarantees of performance on other datasets or devices. See the linked thesis and manuscript for definitions, uncertainty, and limitations.

## Repository contents

| Path | Contents |
| --- | --- |
| [`notebooks/`](notebooks/) | Training, benchmarking, calibration, and evaluation notebooks |
| [`scripts/`](scripts/) | Data-preparation and evaluation helper scripts |
| [`annotations/`](annotations/) | Curated LabelMe annotation exports |
| [`data/splits/`](data/splits/) | Cross-validation and held-out split manifests and metadata |
| [`results/`](results/) | Experimental and comparison CSVs, figures, and checkpoint hash manifest |
| [`docs/`](docs/) | Final thesis, manuscript, source files, diagrams, and defense slides |

## Reproducing the workflows

```bash
git clone https://github.com/mhjayeed715/pumpkin-leaf-disease-localization-severity.git
cd pumpkin-leaf-disease-localization-severity
python -m pip install -r requirements.txt
kaggle datasets download -d tahmidmir/pumpkin-leaf-diseases-dataset-from-bangladesh --unzip -p data/raw
```

The notebooks were developed for GPU/Colab workflows. Review each notebook's configuration and set its dataset path to the downloaded files before running; the data manifests and notebook paths should be checked together when reproducing an experiment.

## Model weights, demo, and publication status

- Trained weight binaries are **not included** in this repository. The [`checkpoint guide`](checkpoints/README.md) links to the supplied Google Drive folders for weights, severity-pipeline outputs, and run artifacts; Drive access depends on the folder's sharing permissions. [`results/CHECKPOINT_HASHES.md`](results/CHECKPOINT_HASHES.md) records expected checkpoint metadata and hashes.
- This repository contains research notebooks and scripts, not a packaged or deployed end-user application.
- The manuscript identifies the *Journal of Plant Physiology* as a planned venue after the thesis defense. It has not yet been submitted or published.

## License and data terms

The repository's MIT license applies to project code. The upstream dataset remains subject to Kaggle and dataset-owner terms; consult the source page before reuse or redistribution.
