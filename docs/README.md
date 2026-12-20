# Thesis and Research Materials

This folder collects the final thesis deliverables and their editable source. Source archives were extracted so the files can be reviewed and edited directly.

## Thesis

- [Final thesis PDF](thesis/Pumpkin_Thesis_Book.pdf) — 95-page submission copy.
- [Thesis LaTeX source](thesis/latex/) — source tree from the supplied LaTeX package.

## Research manuscript

The manuscript PDF and LaTeX source are not currently stored in this repository. The planned venue is *Journal of Plant Physiology*; the manuscript has not been submitted or published.

## Defense and diagrams

- [Defense slides](defense/Thesis_Defense_Slides.pptx)
- [Methodology workflow](figures/methodology_workflow.jpeg)
- [System architecture](figures/system_architecture.png)

## Reproducibility and availability

Training and evaluation code is in [`../notebooks/`](../notebooks/) and [`../scripts/`](../scripts/). Dataset source and split documentation is in [`../data/README.md`](../data/README.md).

Trained model binaries are not included in GitHub. Google Drive links for the checkpoint weights and run artifacts are listed in [`../checkpoints/README.md`](../checkpoints/README.md); access depends on the folders' sharing permissions. The hash list in [`../results/CHECKPOINT_HASHES.md`](../results/CHECKPOINT_HASHES.md) is for integrity checks and is not a substitute for the weights. This repository does not contain a packaged or deployed demo.
