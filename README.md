# PathStrata-Omni

**A histology model distilled from 137 million cellular units and pan-cancer multi-omics predicts therapy response and survival**

> **Repository Status:** Private pre-publication code repository reserved for *Nature Medicine* peer review (`https://github.com/daozhang71/PathStrata-Omni`).
> **Companion Portable Weights & Workstation Archive (Private):** `https://huggingface.co/daozhang71/PathStrata-Omni-v3`

## Overview
`PathStrata-Omni` partitions routine brightfield H&E whole-slide images into viable tumor core, invasive margin, and lymphoid-aggregate (TLS-candidate) zones via a 53.6-ms Beer-Lambert optical gate, combines dual-scale frozen Virchow2 features with nuclear morphometry calibrated across 137.3 million cells and spatial transcriptomic capture units, and applies fold-internal cross-modal distillation to infer 16 molecular pathway programs (`M01`–`M16`), 11-class therapy response probabilities, and 10-year survival risk scores without requiring molecular assays at inference.

## Quick Verification & CLI Usage
```bash
# Unpack full directory hierarchy (scripts/, tests/, manifests/, protocols/, docs/)
tar -xzf PathStrata-Omni-v3.0-Full-Source-Tree.tar.gz

# Verify SHA-256 digests of portable weight bundles (from Hugging Face repo) and run demo slide inference
python3 scripts/pathstrata_cli.py verify
python3 scripts/pathstrata_cli.py predict --demo-slide TCGA-05-4402 --model-version v3

# Run end-to-end provenance, zero-overlap, and figure verification suite
python3 -m unittest tests/test_omni_v3_13336_and_figures.py -v
```

## License
Apache License 2.0 (Research Use Only; not cleared for primary diagnostic clinical decision-making).
