#!/usr/bin/env python3
"""Numerical regression & end-to-end WSI optical-sampling tests for PathStrata-Omni v3.0."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from pathstrata_infer import (
    describe_local_131,
    extract_3zone_windows_from_wsi,
    segment_thumbnail_7_compartments,
    verify_checkpoints_and_smoke_test,
)


class TestPathStrataInference(unittest.TestCase):
    def test_checkpoint_digests_and_numerical_regression(self) -> None:
        repo_dir = Path(__file__).resolve().parent
        res = verify_checkpoints_and_smoke_test(repo_dir)
        self.assertEqual(res["status"], "verified")
        self.assertEqual(len(res["checkpoints_verified"]), 4)
        self.assertEqual(res["layerA_classes"], 8)
        self.assertEqual(res["layerB_segpath_lineages"], 8)
        self.assertEqual(res["layerB_orion_markers"], 16)
        self.assertEqual(res["layerC_programs"], 6)
        self.assertEqual(res["pathway_modules"], 16)
        self.assertEqual(res["regimen_groups"], 11)

        pred = res["sample_tcga_luad_predictions"]
        ab = pred["layerAB"]
        lc = pred["layerC"]
        ld = pred["layerD"]

        # Probability simplex & exact numerical regression checks on public TCGA-LUAD fixture (TCGA-05-4244)
        self.assertAlmostEqual(sum(ab["layerA_nuclear_8class_mean_probabilities"].values()), 1.0, places=3)
        self.assertAlmostEqual(ab["layerB_segpath_8lineage_if_probabilities"]["panCK"], 0.5361, places=4)
        self.assertAlmostEqual(ab["layerB_orion_16marker_cycif_zscores"]["CD8a"], 2.1471, places=4)
        self.assertAlmostEqual(lc["six_functional_gene_programs_zscore"]["lymphoid_ici"], 1.2056, places=4)
        self.assertAlmostEqual(ld["pathway_modules_16_zscore"]["M12_cell_cycle_proliferation"], 1.0052, places=4)
        self.assertAlmostEqual(ld["regimen_response_predictions"]["immunotherapy"]["predicted_orr_probability"], 0.6186, places=4)
        self.assertAlmostEqual(ld["survival_risk"]["os"]["he_only_log_hazard_index"], 0.8290, places=4)
        self.assertAlmostEqual(ld["survival_risk"]["os"]["distilled_omics_branch_log_hazard"], 0.4650, places=4)

    def test_optical_gate_and_wsi_window_extraction(self) -> None:
        rng = np.random.default_rng(2026)
        # Construct deterministic H&E-like TIFF with glass border, dark fold, RBC region, and purple viable tissue
        wsi = np.full((512, 512, 3), 240, dtype=np.uint8)
        wsi[64:448, 64:448] = np.stack([
            rng.integers(135, 195, size=(384, 384), dtype=np.uint8),
            rng.integers(95, 155, size=(384, 384), dtype=np.uint8),
            rng.integers(145, 210, size=(384, 384), dtype=np.uint8),
        ], axis=-1)
        wsi[80:110, 80:110] = 20  # dark fold/ink (compartment 1)
        wsi[120:150, 80:110] = np.array([220, 70, 70], dtype=np.uint8)  # hemorrhage (compartment 2)

        seg = segment_thumbnail_7_compartments(wsi)
        self.assertAlmostEqual(sum(seg["fractions_of_whole_slide"].values()), 1.0, places=5)
        self.assertAlmostEqual(sum(seg["fractions_within_useful_tissue"].values()), 1.0, places=5)
        self.assertGreater(seg["fractions_of_whole_slide"]["fold_or_pen_artifact"], 0.0)
        self.assertGreater(seg["fractions_of_whole_slide"]["hemorrhage_or_rbc_pool"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tif_p = Path(tmp) / "test_slide.tiff"
            tifffile.imwrite(str(tif_p), wsi)
            pack = extract_3zone_windows_from_wsi(tif_p)
            self.assertEqual(pack["rgb_windows_32"].shape, (32, 224, 224, 3))
            desc = describe_local_131(pack["rgb_windows_32"][:, 100:124, 100:124])
            self.assertEqual(desc.shape, (32, 131))
            self.assertTrue(np.isfinite(desc).all())


if __name__ == "__main__":
    unittest.main()
