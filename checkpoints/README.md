# Model Checkpoints

Model weight binaries are hosted in Google Drive rather than committed to this repository. Use the supplied folders below; access depends on the Google Drive sharing permissions.

| Contents | Google Drive folder |
| --- | --- |
| Trained checkpoint weights | [Weights folder](https://drive.google.com/drive/folders/12GYPDj72KBLCx7rYJcSKzjy8t6sLg0ke?usp=sharing) |
| Severity-pipeline outputs and run artifacts | [pumpkin_severity_runs](https://drive.google.com/drive/folders/1ayh2vb_Wv_k1Jc_yS71VmlDDho__89ao?usp=sharing) |
| Stage-0 classifiers (`best_resnet50_clean_excl35.pth`, `best_dinov2_linear_probe.pth`), Stage-1 detector folds (`yolo11n_fold*.pt`, `rtdetr_l_fold*.pt`), and run logs | [pumpkins runs](https://drive.google.com/drive/folders/1JZ7GrB9eKyA9EihnwFeu-JdITJCPy96e?usp=sharing) |

[`../results/CHECKPOINT_HASHES.md`](../results/CHECKPOINT_HASHES.md) lists checkpoint paths, roles, sizes, and recorded SHA-256 values from the experiment artifacts. It is an integrity manifest only: it does not contain model weights and cannot be used to download or run the models.

Verify downloaded files against the corresponding SHA-256 values before use. The manifests describe expected files; they do not guarantee that each file is present in the shared folders.
