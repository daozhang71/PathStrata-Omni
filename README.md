# PathStrata-Omni

**Routine histology informed by 137 million cells and multi-omics predicts cancer pathways, response and survival**

Shaoqiu Chen, Hao Chi, Hua Yang, Yongmiao Wang, Li Ma, Youping Deng  
Department of Quantitative Health Sciences, John A. Burns School of Medicine, University of Hawaii at Manoa  
Correspondence: `shaoqiu@hawaii.edu`, `dengy@hawaii.edu`

---

## Overview

PathStrata-Omni partitions diagnostic hematoxylin and eosin (H&E) whole-slide images via a Beer-Lambert seven-compartment optical gate into viable **tumor core**, **invasive margin**, and **lymphoid-aggregate (TLS-candidate)** zones, applies local cellular and spatial projections atop frozen `paige-ai/Virchow2` tile embeddings, and uses cross-modal multi-omics distillation to infer **16 oncology pathway modules (`M01`–`M16`)**, **11 therapy regimen response scores**, and **overall / progression-free survival risk** from routine H&E slides without requiring molecular assays at inference.

> **Research Use Only**: This repository and accompanying workstation are intended strictly for academic research and retrospective evaluation.

## Repository Contents

- `pathstrata_infer.py` — Standalone optical gating, three-zone aggregation, 16-pathway distillation, and 11-regimen / survival MIL inference CLI.
- `omni-layerAB-heads.npz`, `omni-layerC-heads.npz`, `pathstrata-omni-v3-heads.npz` — Portable serialized head checkpoints (`1.42 MB` total; SHA-256 verified via `weights_manifest.json`).
- `pathstrata_studio.html` — Zero-dependency single-file HTML5/Canvas/SVG research workstation.
- `requirements.txt` & `environment.yml` — Python / Conda environment specifications.
- `test_inference.py` — Automated checkpoint SHA-256 and inference verification test.
- `LICENSE` — Apache License 2.0.

## Quick Start

```bash
conda env create -f environment.yml
conda activate pathstrata-omni

# Verify checkpoint SHA-256 checksums and run deterministic smoke inference
python pathstrata_infer.py --verify
python -m unittest test_inference.py
```

## Model Checkpoints

Portable Layer A–D head checkpoints are archived on Hugging Face (`daozhang71/PathStrata-Omni-v3`), while frozen Virchow2 tile encoder weights are available from `paige-ai/Virchow2` under their academic research terms.
