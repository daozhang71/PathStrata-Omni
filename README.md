# PathStrata-Omni

**Anatomy-resolved routine histology generalizes multi-omic, therapy and survival prediction across diverse populations**

Shaoqiu Chen, Hao Chi, Hua Yang, Yongmiao Wang, Li Ma, Youping Deng  
Department of Quantitative Health Sciences, John A. Burns School of Medicine, University of Hawaii at Manoa  
Correspondence: `shaoqiu@hawaii.edu`, `dengy@hawaii.edu`

---

## Overview

PathStrata-Omni partitions diagnostic hematoxylin and eosin (H&E) whole-slide images via an empirical seven-compartment log-intensity optical gate (`0=blank_glass`, `1=fold/pen`, `2=hemorrhage`, `3=necrosis/fibrosis`, `4=invasive_margin`, `5=tumor_core`, `6=tls_candidate`) into viable **invasive margin**, **tumor core**, and **lymphoid-aggregate (TLS-candidate)** zones, projects `20x` (`0.50 um/px`) multi-scale `paige-ai/Virchow2` tile embeddings alongside a `131-D` central optical-density morphometric descriptor, and applies cross-modal multi-omics distillation (`z_omni` across RPPA, bulk RNA-seq, and tumor-immune signatures) and cross-zone gated-attention multiple-instance learning across **8 nuclear lineages (Layer A)**, **multiplex immunofluorescence / immunohistochemistry biomarkers (Layer B)**, **spatial transcriptomic programs (Layer C)**, and **16 oncology pathway modules (`M01`–`M16`), 11 therapy regimen classes, and organ-conditioned Empirical-Bayes survival risk (Layer D)**.

> **Research Use Only**: This repository and accompanying workstation are intended strictly for academic research and retrospective evaluation.

## Repository Contents

- `pathstrata_infer.py` — End-to-end whole-slide `.svs/.tiff/.ndpi` optical gating, 32-window sampling, `Virchow2` encoding, and Layer A–D inference CLI.
- `omni-layerAB-heads.npz`, `omni-layerC-heads.npz`, `pathstrata-omni-v3-heads.npz`, `wsi-window-encoder-heads.npz` — Portable serialized checkpoints (SHA-256 verified via `weights_manifest.json`).
- `examples/tcga_luad_sample_32win.npz` — Public TCGA-LUAD (`TCGA-05-4244`) 32-window fixture for deterministic offline verification and numerical regression testing.
- `pathstrata_studio.html` — Zero-dependency single-file HTML5/Canvas/SVG research workstation.
- `requirements.txt` & `environment.yml` — Pinned Python / Conda environment specifications.
- `test_inference.py` — Automated SHA-256, optical-gating, Layer A–D numerical regression test suite.
- `LICENSE` — Apache License 2.0.

## Quick Start

```bash
conda env create -f environment.yml
conda activate pathstrata-omni

# 1. Verify all 4 checkpoint SHA-256 digests and run full Layer A-D regression tests
python pathstrata_infer.py --verify
python -m unittest test_inference.py

# 2. Run inference on the bundled public TCGA-LUAD 32-window slide fixture
python pathstrata_infer.py --tokens-npz examples/tcga_luad_sample_32win.npz --project-id TCGA-LUAD

# 3. Run full end-to-end inference directly from a raw .svs/.tiff whole-slide image
#    (requires academic access to `paige-ai/Virchow2` on Hugging Face or `--virchow2-source /path/to/virchow2`)
python pathstrata_infer.py --wsi /path/to/diagnostic_slide.svs --project-id TCGA-LUAD --age 65 --stage 2
```
