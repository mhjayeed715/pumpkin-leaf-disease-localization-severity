# Model Checkpoints

All trained model weights are hosted on Google Drive due to GitHub file size limits.

## Download Link
> **Google Drive:** *(link to be added by Jayeed after Drive upload)*

## Checkpoint Index

| Architecture | Folds | Files | Params |
|:---|:---:|:---|:---|
| DualTaskUNet CV5 | 5 | `dualtaskunet_fold1-5.pth` | 31.04M |
| Two-Stage U-Net CV5 | 5×2 | `twostage_unet_cascade_leaf/lesion_fold1-5.pth` | 49.54M |
| LinkNet-ResNet18 CV5 | 5×2 | `linknet_resnet18_leaf/lesion_fold1-5.pth` | 11.54M |
| DeepLabV3+ CV5 | 5×2 | `deeplabv3plus_leaf/lesion_fold1-5.pth` | 3.21M |
| YOLO11n CV5 | 5 | `yolo11n_fold1-5.pt` | detection |
| RT-DETR-L CV5 | 5 | `rtdetr_l_fold1-5.pt` | detection |
| ResNet50 clean excl-35 | 1 | `best_resnet50_clean_excl35.pth` | classifier |
| ResNet50 Kumar seed42 | 1 | `best_resnet50_kumar_seed42.pth` | classifier |
| DINOv2 Linear Probe | 1 | `best_dinov2_linear_probe.pth` | classifier |

## SHA-256 Hashes
See `results/CHECKPOINT_HASHES.md` for integrity verification hashes.
