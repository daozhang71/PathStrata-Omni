#!/usr/bin/env python3
"""Comprehensive end-to-end verification tests for PathStrata-Omni (v3.0) across 13,336 WSIs,
1.37M single nuclei, 59 spatial transcriptomics slides (70.6M cells), 13,129 multi-omics patients,
and the complete 9-figure Nature / Science purist vector suite (Figure 0 + Main Figures 1-8).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OMNI_DIR = ROOT / "records/development/omni-expansion"
FIG_DIR = ROOT / "records/development/pathstrata-pan2048/figures"
FILE_LIMIT = 8 * 1024**2


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestPathStrataOmniV3AndFigures(unittest.TestCase):
    def test_01_file_size_budget_and_locked_v1_hygiene(self) -> None:
        for d in (ROOT / "manifests", OMNI_DIR):
            for f in d.glob("*"):
                if f.is_file():
                    self.assertLessEqual(f.stat().st_size, FILE_LIMIT, f"File exceeds 8 MiB backup limit: {f}")

        v1 = json.loads((ROOT / "records/development/unified-he-release-v1.json").read_text(encoding="utf-8"))
        self.assertIn("1.0.0", str(v1["release_version"]))

    def test_02_omni_layerAB_million_cells_and_segpath_if(self) -> None:
        rab = json.loads((OMNI_DIR / "layerAB-million-cell-results.json").read_text(encoding="utf-8"))
        sc = rab["dataset_scale_summary"]
        self.assertEqual(sc["total_real_extracted_single_nuclei"], 1366794)
        self.assertEqual(sc["unique_human_organs_count"], 28)
        self.assertEqual(sc["segpath_official_catalog_total_paired_patches"], 158687)
        self.assertEqual(sc["orion_total_wsis"], 41)

        hyg = rab["strict_leakage_hygiene_audit"]
        self.assertEqual(hyg["train_vs_external_group_overlap"], 0)
        self.assertEqual(hyg["train_vs_monusac_monuseg_tcga_overlap"], 0)
        self.assertEqual(hyg["segpath_specimen_overlap"], 0)
        self.assertEqual(hyg["mist_patient_overlap"], 0)

        seg = rab["layerB_segpath_8lineage_heldout_test"]
        self.assertGreater(seg["macro_mean_auroc"], 0.93)
        self.assertGreater(seg["delta_auroc_vs_morphology_only"], 0.11)

    def test_03_omni_layerC_59wsi_20organ_spatial_transcriptomics(self) -> None:
        rc = json.loads((OMNI_DIR / "layerC-omni-spatial-results.json").read_text(encoding="utf-8"))
        ov = rc["cohort_overview"]
        self.assertEqual(ov["num_specimens"], 59)
        self.assertEqual(ov["num_distinct_organs"], 20)
        self.assertGreaterEqual(ov["total_slide_cells_or_2um_squares"], 70000000)
        self.assertTrue(ov["all_specimens_positive_registration_qc"])
        self.assertTrue(ov["zero_overlap_locks_verified"])

        looo = rc["leave_one_organ_out_cross_cancer_ridge"]["six_functional_gene_programs_full_112um_regional_pooling"]["global_summary"]
        self.assertGreater(looo["pathstrata_virchow2_morph"]["macro_organ_hotspot_auroc"], 0.68)
        self.assertGreater(looo["pathstrata_virchow2_morph"]["macro_specimen_hotspot_auroc"], 0.70)

    def test_04_omni_layerD_13336_wsi_and_13129_multiomics(self) -> None:
        rd = json.loads((OMNI_DIR / "omni-clinical-and-omics-results.json").read_text(encoding="utf-8"))
        cd = rd["cohort_discovery"]
        self.assertEqual(cd["tcga"]["tcga_total_patients"], 9752)
        self.assertEqual(cd["external_non_tcga"]["external_total_patients"], 3584)
        self.assertEqual(cd["combined_wsi_patients"], 13336)
        self.assertEqual(cd["combined_3zone_windows"], 426752)
        self.assertEqual(cd["external_non_tcga"]["tcga_barcode_overlap_count"], 0)

        os_d = rd["task_1_pan_tcga_survival_and_scaling"]["os"]
        self.assertGreater(os_d["pan_cancer_pooled_c_index"]["pathstrata_omni_combined"], 0.78)
        self.assertGreater(os_d["within_project_macro_c_index"]["pathstrata_omni_combined"], 0.648)
        self.assertGreater(os_d["kaplan_meier_oof_stratification"]["pan_cancer_pooled_median_split"]["hazard_ratio"], 5.5)
        self.assertIn("empirical_km_curve", os_d["kaplan_meier_oof_stratification"]["pan_cancer_pooled_median_split"])

        ext = rd["task_3_zero_shot_external_non_tcga_validation"]
        self.assertEqual(ext["external_training_leakage_percent"], 0.0)
        ext_os = ext["zero_shot_survival"]["os"]["arms"]["pathstrata_omni_plus_clinical"]
        self.assertGreater(ext_os["overall_pooled_c_index"], 0.65)
        self.assertGreater(ext_os["km_overall_high_vs_low"]["hazard_ratio"], 2.4)

        ext_th = ext["zero_shot_therapy_and_trials"]
        self.assertGreater(ext_th["all_external_non_tcga_recist_orr"]["pathstrata_omni_plus_clinical"]["auroc"], 0.64)
        self.assertGreater(ext_th["hcmi_cmdc_recist_orr"]["pathstrata_omni_plus_clinical"]["auroc"], 0.70)

        om = rd["task_4_multiomics_10000plus_benchmark"]
        self.assertEqual(om["staging_and_matching_counts"]["staged_combined_tcga_plus_cptac_multiomics_patients"], 13129)
        self.assertEqual(om["tcga_5fold_oof_multiomics_prediction"]["rnaseq_256_genes"]["targets_significant_p05_fraction"], 1.0)
        self.assertEqual(om["tcga_5fold_oof_multiomics_prediction"]["rppa_198"]["targets_significant_p05_fraction"], 1.0)
        self.assertGreater(om["tcga_5fold_oof_c1_c6_immune_subtypes"]["pathstrata_omni_3zone"]["macro_ovr_auroc"], 0.74)

    def test_05_release_manifest_and_cli_v3(self) -> None:
        rel = json.loads((ROOT / "manifests/pathstrata_omni_v3_release.json").read_text(encoding="utf-8"))
        self.assertLess(rel["total_portable_weights_mib"], 2.0)
        for info in rel["portable_weight_bundles"].values():
            p = ROOT / info["path"]
            self.assertTrue(p.is_file())
            self.assertEqual(_sha256(p), info["sha256"])

        out = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/pathstrata_cli.py"), "predict", "--demo-slide", "TCGA-05-4402", "--model-version", "v3"],
            cwd=ROOT,
            text=True,
        )
        pred = json.loads(out)
        self.assertEqual(pred["model"], "PathStrata-Omni")
        self.assertEqual(pred["version"], "3.0.0")
        self.assertEqual(len(pred["virtual_multiomics_16_modules_zscore"]), 16)
        self.assertEqual(len(pred["drug_response_predictions"]), 11)

    def test_06_all_nine_nature_science_vector_figures_type42(self) -> None:
        stems = [
            "Figure_0_Graphical_Abstract",
            "Figure_1_Architecture_and_Diagnostic_Gate",
            "Figure_2_ThreeLayer_SOTA_Benchmark",
            "Figure_3_Cellular_Foundation_and_Molecular_Validation",
            "Figure_4_PanOncology_MultiDrug_RECIST",
            "Figure_5_Mechanism_Specific_Spatial_Attribution",
            "Figure_6_PanCancer_32Type_Survival_Atlas",
            "Figure_7_Clinical_Translation_and_Turnkey_Studio",
            "Figure_8_Mega_Cohort_Scaling_and_External_Validation",
        ]
        for stem in stems:
            for ext in ("pdf", "svg", "png"):
                fp = FIG_DIR / f"{stem}.{ext}"
                self.assertTrue(fp.is_file(), f"Missing {fp}")
                self.assertGreater(fp.stat().st_size, 15_000, f"Too small: {fp}")
                self.assertLess(fp.stat().st_size, FILE_LIMIT, f"Exceeds 8 MiB: {fp}")
            if stem != "Figure_0_Graphical_Abstract":
                f_out = subprocess.check_output(["pdffonts", str(FIG_DIR / f"{stem}.pdf")], text=True)
                self.assertNotIn("Type 3", f_out, f"Bitmap Type 3 font detected in {stem}.pdf")
                self.assertIn("TrueType", f_out, f"Missing embedded TrueType font in {stem}.pdf")

    def test_07_plan_a_nature_suite_studio_v5_and_manuscript(self) -> None:
        plan_a_dir = OMNI_DIR / "figures"
        plan_a_stems = [
            "Figure_0_Graphical_Abstract",
            "Main_Figure_1_MultiScale_Atlas_and_Architecture",
            "Main_Figure_2_SingleCell_MultiplexIF_and_Spatial_SOTA",
            "Main_Figure_3_CrossModal_MultiOmics_Distillation",
            "Main_Figure_4_PanOncology_MultiDrug_RECIST_and_Scaling",
            "Main_Figure_5_PanCancer_and_Locked_External_Survival_Trials",
            "Main_Figure_6_Clinical_Workstation_and_Hospital_Deployment",
            "Extended_Data_Figure_1_Cellular_and_IHC_Validation",
            "Extended_Data_Figure_2_Spatial_Transcriptomics_20Organs",
            "Extended_Data_Figure_3_MultiDrug_Gain_and_PureHE_Ablations",
            "Extended_Data_Figure_4_External_Cohorts_and_Scanner_QC",
        ]
        for stem in plan_a_stems:
            for ext in ("pdf", "svg", "png"):
                fp = plan_a_dir / f"{stem}.{ext}"
                self.assertTrue(fp.is_file(), f"Missing Plan A figure: {fp}")
                self.assertGreater(fp.stat().st_size, 15_000, f"Too small: {fp}")
                self.assertLess(fp.stat().st_size, FILE_LIMIT, f"Exceeds 8 MiB: {fp}")
            if stem != "Figure_0_Graphical_Abstract":
                f_out = subprocess.check_output(["pdffonts", str(plan_a_dir / f"{stem}.pdf")], text=True)
                self.assertNotIn("Type 3", f_out, f"Bitmap Type 3 font detected in {stem}.pdf")
                self.assertIn("TrueType", f_out, f"Missing embedded TrueType font in {stem}.pdf")

        v5_out = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/pathstrata_v5_omni_studio.py"), "verify"],
            cwd=ROOT,
            text=True,
        )
        v5_json = json.loads(v5_out)
        self.assertEqual(v5_json["status"], "verified")
        self.assertLess(v5_json["bytes"], FILE_LIMIT)

        ms_en = (ROOT / "docs/manuscript_nature_medicine_pathstrata_omni.md").read_text(encoding="utf-8")
        ms_zh = (ROOT / "docs/manuscript_pathstrata_omni_zh_guide.md").read_text(encoding="utf-8")
        self.assertIn("13,336", ms_en)
        self.assertIn("PathStrata-Omni Clinical Studio v5.0", ms_en)
        self.assertIn("Extended Data Figure 4", ms_en)
        self.assertIn("Studio v5.0", ms_zh)


if __name__ == "__main__":
    unittest.main()
