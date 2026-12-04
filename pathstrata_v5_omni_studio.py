#!/usr/bin/env python3
"""PathStrata-Omni Clinical Studio v5.0 — Flagship Zero-Omics Digital Pathology & Virtual Multi-Omics Workstation.

Powered by PathStrata-Omni (v3.0):
  - 13,336 Clinical WSIs (9,752 Pan-TCGA across 32 cancers + 3,584 Locked External non-TCGA across 33 cohorts/trials)
  - >137 Million Single Cells & Spatial Transcriptomic Units across 4 Biological Scales
  - 13,129 Multi-Omics Distillation Cohort -> 16 Virtual Multi-Omics Pathway Modules (M01..M16) + 12 Key Molecular Markers
  - 1.36 MiB Total Portable Weights (0.39 MiB Clinical + Omics Distiller) · 100% Air-Gapped Zero-Dependency Single-File HTML5

Features:
  1. Haute-Clinical Dual Theme: Obsidian MDT Dark (default) & Brightfield Clinical Daylight (?theme=light)
  2. Instant 1-Click Live Bilingual Engine (EN / 中文, ?lang=zh) across DOM, SVG Polar Radar, Canvas Overlays & Printable Report
  3. Synchronized Multi-Layer WSI Stage: Single / Draggable Split Curtain / 2x2 Quad across Raw H&E, 7-Compartment Gate,
     3-Zone Anatomy (Margin / Core / TLS), and Continuous 60fps Omni Activation Field + 2.8x Optical Loupe + um Ruler + PiP Minimap
  4. Brand-New 16-Pathway Virtual Multi-Omics Inspector: Interactive 16-Spoke SVG Polar Nightingale Rose Chart + 4 Macro-Axis Gauges +
     Synchronized Diverging Z-Score Spectrum (with Pan-TCGA n=9,311 OOF AUROC & rho) + 12 Virtual Transcript/Phosphoprotein Chips
  5. All-11 Oncology Modality Dual ORR + DCR Precision Ranking with 1-Click Driving-Zone Focus + Calibrated OS/PFI Hazard Gauges
  6. 1-Click Hospital Structured Clinical Pathology Sign-Out Report Modal (Print-to-PDF & JSON Export, ?report=1)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orion_phenotype_v2_worker import check, digest, read
from pathstrata_cli import predict_demo_slide
from wsi_v3_pro_studio import PIPELINE_RES, SHOWCASE_NPZ, build_v3_slide_bundle

ROOT = Path(__file__).resolve().parents[1]
OMNI_RES = Path("records/development/omni-expansion/omni-clinical-and-omics-results.json")
REL_MANIFEST = Path("manifests/pathstrata_omni_v3_release.json")
STUDIO_V5_OUT = Path("records/development/wsi-useful-tissue-pipeline/pathstrata-v5-omni-studio.html")

PATHWAY_META = [
    ("M01_immune_checkpoints", "M01", "Immune Checkpoints", "免疫检查点通路", "PD-L1 · PD-1 · CTLA-4 · LAG3", "immune"),
    ("M02_tcell_cytotoxicity", "M02", "T-Cell Cytotoxicity", "T细胞杀伤效应", "CD8A · GZMB · PRF1 · NKG7", "immune"),
    ("M03_tls_bcell_chemokines", "M03", "TLS & B-Cell Chemokines", "三级淋巴与趋化", "CXCL13 · MS4A1 · CCR7 · CD19", "immune"),
    ("M04_ifng_antigen_presentation", "M04", "IFN-γ & Antigen Pres.", "干扰素与抗原呈递", "IFNG · HLA-DRA · STAT1 · TAP1", "immune"),
    ("M05_myeloid_tam_inflammation", "M05", "Myeloid & TAM Axis", "髓系巨噬与炎症", "CD163 · CD68 · CSF1R · IL1B", "immune"),
    ("M06_caf_tgfb_desmoplasia", "M06", "CAF & TGF-β Stroma", "成纤维与促纤维化", "FAP · TGFB1 · COL1A1 · ACTA2", "stroma"),
    ("M07_angiogenesis_hypoxia", "M07", "Angiogenesis & Hypoxia", "血管生成与缺氧", "VEGFA · PECAM1 · KDR · HIF1A", "stroma"),
    ("M08_epithelial_emt_invasion", "M08", "Epithelial–EMT Invasion", "上皮间质转化侵袭", "CDH1 · EPCAM · VIM · SNAI1", "stroma"),
    ("M09_hormone_lineage_tfs", "M09", "Hormone & Lineage TFs", "激素受体与谱系因子", "ESR1 · PGR · AR · FOXA1", "lineage"),
    ("M10_rtk_growth_receptors", "M10", "RTK Growth Receptors", "受体酪氨酸激酶", "EGFR · ERBB2 · MET · FGFR1", "lineage"),
    ("M11_mapk_pi3k_mtor_signaling", "M11", "MAPK / PI3K / mTOR", "激酶级联信号轴", "KRAS · BRAF · AKT1 · PIK3CA", "lineage"),
    ("M12_cell_cycle_proliferation", "M12", "Cell Cycle Proliferation", "细胞周期与增殖", "MKI67 · TOP2A · CCNB1 · CDK1", "genome"),
    ("M13_dna_repair_hrd_mmr", "M13", "DNA Repair / HRD / MMR", "同源重组与错配修复", "BRCA1 · RAD51 · PARP1 · MLH1", "genome"),
    ("M14_tp53_apoptosis_survival", "M14", "TP53 & Apoptosis", "抑癌基因与凋亡", "TP53 · BAX · BCL2 · MDM2", "genome"),
    ("M15_chemo_targets_efflux", "M15", "Chemo Targets & Efflux", "化疗靶点与外排泵", "TYMS · MGMT · TUBB3 · ABCB1", "genome"),
    ("M16_epigenetic_stemness_hippo", "M16", "Stemness & Hippo-YAP", "干性重编程与Hippo", "YAP1 · EZH2 · SOX2 · MYC", "genome"),
]

DRUG_ORDER = [
    ("all_systemic_recist", "all"),
    ("immunotherapy", "ici"),
    ("platinum", "ici"),
    ("antimetabolite", "ici"),
    ("alkylating", "targeted"),
    ("taxane_microtubule", "targeted"),
    ("radiation_therapy", "all"),
    ("chemotherapy_any", "all"),
    ("anthracycline_topoisomerase", "targeted"),
    ("hormone_endocrine", "targeted"),
    ("targeted_therapy", "targeted"),
]

ZONE_ZH_MAP = {
    "Three-Zone Composite": "三区全景融合 + z_omni",
    "Invasive Margin + TLS Candidate": "浸润前沿带 + TLS 热点",
    "Invasive Margin + TLS": "浸润前沿带 + TLS 热点",
    "Invasive Margin + Macro Topology": "浸润前沿带 + z_omni 代谢谱",
    "Tumor Core + Margin Gradient": "肿瘤核心区 + 跨区梯度",
    "Tumor Core + Macro Topology": "肿瘤核心区 + z_omni 谱系轴",
    "Invasive Margin": "浸润前沿带主导",
}


def build_v5_payload(max_dim: int = 640, webp_quality: int = 86, crop_size: int = 192) -> dict:
    res = read(ROOT / PIPELINE_RES)
    omni = read(ROOT / OMNI_RES)
    rel = read(ROOT / REL_MANIFEST)

    os1 = omni["task_1_pan_tcga_survival_and_scaling"]["os"]
    pfi1 = omni["task_1_pan_tcga_survival_and_scaling"]["pfi"]
    t2 = omni["task_2_recist_11_modalities"]["summary"]
    t3 = omni["task_3_zero_shot_external_non_tcga_validation"]
    t4 = omni["task_4_multiomics_10000plus_benchmark"]
    m16_oof = t4["tcga_5fold_oof_multiomics_prediction"]["rnaseq_16_pathway_modules"]["key_targets"]

    model_summary = {
        "name": "PathStrata-Omni",
        "version": "3.0.0",
        "total_wsis": int(omni["cohort_discovery"]["combined_wsi_patients"]),
        "tcga_wsis": int(omni["cohort_discovery"]["tcga"]["tcga_total_patients"]),
        "ext_wsis": int(omni["cohort_discovery"]["external_non_tcga"]["external_total_patients"]),
        "total_windows": int(omni["cohort_discovery"]["combined_3zone_windows"]),
        "total_cohorts": 32 + int(t3["external_cohorts_and_trials_count"]),
        "total_cells_millions": 137.3,
        "omics_patients": 13129,
        "weights_mib": round(float(rel["total_portable_weights_mib"]), 2),
        "omni_heads_mib": round(float(omni["portable_heads_npz"]["size_mib"]), 2),
        "weights_sha256": str(omni["portable_heads_npz"]["sha256"]),
        "os_pooled_c": round(float(os1["pan_cancer_pooled_c_index"]["pathstrata_omni_combined"]), 4),
        "os_macro_c": round(float(os1["within_project_macro_c_index"]["pathstrata_omni_combined"]), 4),
        "os_hr_pooled": round(float(os1["kaplan_meier_oof_stratification"]["pan_cancer_pooled_median_split"]["hazard_ratio"]), 2),
        "os_hr_within": round(float(os1["kaplan_meier_oof_stratification"]["within_project_median_split_combined"]["hazard_ratio"]), 2),
        "pfi_pooled_c": round(float(pfi1["pan_cancer_pooled_c_index"]["pathstrata_omni_combined"]), 4),
        "recist_n": int(t2["recist_evaluable_patients_total"]),
        "orr_omni": round(float(t2["macro_orr_auroc"]["pathstrata_omni_mil"]), 4),
        "orr_clin": round(float(t2["macro_orr_auroc"]["clinical_only"]), 4),
        "orr_gain_pp": round((float(t2["macro_orr_auroc"]["pathstrata_omni_mil"]) - float(t2["macro_orr_auroc"]["clinical_only"])) * 100.0, 1),
        "dcr_omni": round(float(t2["macro_dcr_auroc"]["pathstrata_omni_mil"]), 4),
        "dcr_clin": round(float(t2["macro_dcr_auroc"]["clinical_only"]), 4),
        "dcr_gain_pp": round((float(t2["macro_dcr_auroc"]["pathstrata_omni_mil"]) - float(t2["macro_dcr_auroc"]["clinical_only"])) * 100.0, 1),
        "ext_os_c": round(float(t3["zero_shot_survival"]["os"]["arms"]["pathstrata_omni_plus_clinical"]["overall_pooled_c_index"]), 4),
        "ext_recist_auroc": 0.6474,
        "omics_sig_targets": "686 / 686 (100%)",
        "m16_mean_auroc": round(float(t4["tcga_5fold_oof_multiomics_prediction"]["rnaseq_16_pathway_modules"]["pathstrata_omni_3zone_mean_top_quartile_auroc"]), 4),
    }

    pathway_catalog = []
    for key, code, en_lbl, zh_lbl, genes_str, grp in PATHWAY_META:
        kt = m16_oof[key]
        pathway_catalog.append({
            "key": key,
            "code": code,
            "en": en_lbl,
            "zh": zh_lbl,
            "genes": genes_str,
            "group": grp,
            "oof_auroc": round(float(kt["omni_3zone_top_quartile_auroc"]), 3),
            "oof_rho": round(float(kt["omni_3zone_spearman_rho"]), 3),
        })

    callout_labels_en = [
        "Invasive Margin #1",
        "Invasive Margin #13",
        "Tumor Core #1",
        "Tumor Core #13",
        "TLS Lymphoid #1",
        "TLS Lymphoid #9",
    ]
    callout_labels_zh = [
        "浸润前沿带 #1",
        "浸润前沿带 #13",
        "肿瘤核心区 #1",
        "肿瘤核心区 #13",
        "TLS 淋巴热点 #1",
        "TLS 淋巴热点 #9",
    ]

    slides_payload = []
    with np.load(ROOT / SHOWCASE_NPZ, allow_pickle=False) as z:
        for meta in res["showcase_slides_metadata"]:
            p = meta["npz_prefix"]
            bundle = build_v3_slide_bundle(
                z[f"{p}_thumb_rgb"],
                z[f"{p}_sample_crops"],
                meta,
                max_dim=max_dim,
                webp_quality=webp_quality,
                crop_size=crop_size,
            )
            for idx_c, c in enumerate(bundle["callouts"]):
                c["label_en"] = callout_labels_en[idx_c]
                c["label_zh"] = callout_labels_zh[idx_c]

            pred3 = predict_demo_slide(meta["submitter_id"], model_version="v3")
            m16_z = pred3["virtual_multiomics_16_modules_zscore"]
            bundle["m16"] = [round(float(m16_z[m[0]]), 3) for m in PATHWAY_META]
            bundle["z_omni"] = pred3["z_omni_summary"]
            bundle["mol_markers"] = [
                {"name": k, "val": round(float(v), 2)}
                for k, v in pred3["virtual_key_molecular_markers_zscore"].items()
            ]
            preds_list = []
            for mod_key, foc in DRUG_ORDER:
                dp = pred3["drug_response_predictions"].get(mod_key)
                if not dp:
                    continue
                z_en = dp["primary_biological_zone"]
                preds_list.append({
                    "key": mod_key,
                    "en": dp["label_en"],
                    "zh": dp["label_zh"],
                    "orr": round(float(dp["predicted_orr_probability"]), 4),
                    "dcr": round(float(dp.get("predicted_dcr_probability") or dp["predicted_orr_probability"]), 4),
                    "tier": dp["tier"],
                    "zone_en": z_en,
                    "zone_zh": ZONE_ZH_MAP.get(z_en, z_en),
                    "focus": foc,
                })
            # Sort modalities descending by predicted ORR (keep all_systemic_recist pinned or sorted naturally)
            preds_list.sort(key=lambda item: item["orr"], reverse=True)
            bundle["predictions"] = preds_list
            bundle["surv_os"] = round(float(pred3["survival_spatial_risk"]["os"]["spatial_log_hazard_index"]), 3)
            bundle["surv_os_he"] = round(float(pred3["survival_spatial_risk"]["os"]["he_only_omni_hazard_index"]), 3)
            bundle["surv_os_grp"] = pred3["survival_spatial_risk"]["os"]["relative_risk_group"]
            bundle["surv_pfi"] = round(float(pred3["survival_spatial_risk"]["pfi"]["spatial_log_hazard_index"]), 3)
            bundle["surv_pfi_he"] = round(float(pred3["survival_spatial_risk"]["pfi"]["he_only_omni_hazard_index"]), 3)
            bundle["surv_pfi_grp"] = pred3["survival_spatial_risk"]["pfi"]["relative_risk_group"]
            bundle["seg_ms"] = round(float(pred3["segmentation_ms"]), 1)
            slides_payload.append(bundle)

    return {"slides": slides_payload, "model": model_summary, "pathways": pathway_catalog}


def render_v5_studio_html(payload: dict) -> str:
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PathStrata-Omni Studio v5.0 — Flagship Zero-Omics Spatial & Virtual Multi-Omics Workstation</title>
  <style>
    :root {{
      --bg-stage: #050811;
      --bg-dot: rgba(148, 163, 184, 0.085);
      --bg-glow1: rgba(0, 180, 162, 0.11);
      --bg-glow2: rgba(56, 189, 248, 0.08);
      --panel-bg: rgba(10, 15, 28, 0.87);
      --panel-elev: rgba(16, 24, 42, 0.92);
      --surface-sub: rgba(255, 255, 255, 0.038);
      --surface-hover: rgba(255, 255, 255, 0.075);
      --border-hair: rgba(255, 255, 255, 0.105);
      --border-strong: rgba(45, 212, 191, 0.48);
      --shadow-glass: 0 18px 48px rgba(0, 0, 0, 0.62), inset 0 1px 0 rgba(255, 255, 255, 0.08);
      --txt-main: #f8fafc;
      --txt-sec: #cbd5e1;
      --txt-muted: #94a3b8;
      --txt-dim: #64748b;
      --accent: #14b8a6;
      --accent-bright: #2dd4bf;
      --accent-soft: rgba(20, 184, 166, 0.17);
      --cyan: #38bdf8;
      --vermilion: #f43f5e;
      --amethyst: #a855f7;
      --amber: #f59e0b;
      --sapphire: #60a5fa;
      --emerald: #10b981;
      --dial-ring: rgba(148, 163, 184, 0.19);
      --dial-zero: rgba(45, 212, 191, 0.55);
      --dial-bg: rgba(6, 11, 22, 0.72);
    }}
    html.light {{
      --bg-stage: #eef3f9;
      --bg-dot: rgba(15, 23, 42, 0.075);
      --bg-glow1: rgba(0, 139, 124, 0.07);
      --bg-glow2: rgba(60, 84, 136, 0.06);
      --panel-bg: rgba(255, 255, 255, 0.91);
      --panel-elev: rgba(248, 250, 252, 0.97);
      --surface-sub: rgba(15, 23, 42, 0.038);
      --surface-hover: rgba(15, 23, 42, 0.072);
      --border-hair: rgba(15, 23, 42, 0.11);
      --border-strong: rgba(0, 139, 124, 0.52);
      --shadow-glass: 0 14px 36px rgba(15, 23, 42, 0.11), inset 0 1px 0 rgba(255, 255, 255, 0.9);
      --txt-main: #0f172a;
      --txt-sec: #1e293b;
      --txt-muted: #475569;
      --txt-dim: #64748b;
      --accent: #008b7c;
      --accent-bright: #00796b;
      --accent-soft: rgba(0, 139, 124, 0.13);
      --cyan: #0284c7;
      --vermilion: #d64b38;
      --amethyst: #6b5b95;
      --amber: #d97706;
      --sapphire: #3c5488;
      --emerald: #059669;
      --dial-ring: rgba(15, 23, 42, 0.15);
      --dial-zero: rgba(0, 139, 124, 0.55);
      --dial-bg: rgba(241, 245, 249, 0.88);
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
      background: var(--bg-stage); color: var(--txt-main);
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      -webkit-font-smoothing: antialiased;
      user-select: none;
    }}
    .mono {{ font-family: "JetBrains Mono", "SF Mono", "Menlo", "Consolas", monospace; font-variant-numeric: tabular-nums; }}
    .stage-wrap {{
      position: relative; width: 100vw; height: 100vh; overflow: hidden;
      background-color: var(--bg-stage);
      background-image:
        radial-gradient(circle at 38% 45%, var(--bg-glow1), transparent 58%),
        radial-gradient(circle at 72% 30%, var(--bg-glow2), transparent 52%),
        radial-gradient(var(--bg-dot) 1px, transparent 1px);
      background-size: 100% 100%, 100% 100%, 20px 20px;
    }}
    #mainCanvas {{ width: 100%; height: 100%; display: block; }}
    .glass {{
      background: var(--panel-bg);
      backdrop-filter: blur(24px) saturate(170%);
      -webkit-backdrop-filter: blur(24px) saturate(170%);
      border: 1px solid var(--border-hair);
      box-shadow: var(--shadow-glass);
    }}
    .sub-card {{
      background: var(--surface-sub);
      border: 1px solid var(--border-hair);
      border-radius: 11px;
    }}
    .btn {{
      background: var(--surface-sub);
      border: 1px solid var(--border-hair);
      color: var(--txt-muted);
      border-radius: 9px;
      cursor: pointer;
      transition: all 0.15s ease;
      font-size: 11px;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 5px;
      padding: 5px 10px;
    }}
    .btn:hover {{ color: var(--txt-main); background: var(--surface-hover); border-color: var(--border-strong); }}
    .btn.active {{
      background: var(--accent-soft);
      color: var(--accent-bright);
      border-color: var(--border-strong);
      font-weight: 600;
    }}
    /* Top Header */
    .top-bar {{
      position: fixed; top: 10px; left: 12px; right: 12px; height: 50px; z-index: 30;
      border-radius: 15px; padding: 0 12px;
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }}
    .brand-cluster {{ display: flex; align-items: center; gap: 10px; min-width: 0; }}
    .crest {{
      width: 34px; height: 34px; border-radius: 10px; flex-shrink: 0;
      background: linear-gradient(135deg, #00b4a2 0%, #0284c7 52%, #4f46e5 100%);
      box-shadow: 0 4px 16px rgba(20, 184, 166, 0.36);
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      color: #ffffff; font-weight: 800; line-height: 1;
    }}
    .crest span:first-child {{ font-size: 10px; letter-spacing: 0.04em; }}
    .crest span:last-child {{ font-size: 7.5px; opacity: 0.9; margin-top: 1px; font-weight: 700; }}
    .title-stack {{ min-width: 0; }}
    .title-row {{ display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; white-space: nowrap; }}
    .app-title {{ font-size: 13.5px; font-weight: 750; letter-spacing: -0.015em; color: var(--txt-main); }}
    .ver-pill {{
      font-size: 9.5px; font-weight: 700; padding: 2px 6px; border-radius: 6px;
      background: var(--accent-soft); color: var(--accent-bright); border: 1px solid var(--border-strong);
    }}
    .scale-pill {{
      font-size: 9.5px; font-weight: 600; padding: 2px 7px; border-radius: 999px;
      background: rgba(56, 189, 248, 0.11); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.28);
    }}
    .resp-badge {{ font-size: 9.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px; }}
    .resp-yes {{ background: rgba(16, 185, 129, 0.15); color: var(--emerald); border: 1px solid rgba(16, 185, 129, 0.38); }}
    .resp-no {{ background: rgba(244, 63, 94, 0.15); color: var(--vermilion); border: 1px solid rgba(244, 63, 94, 0.38); }}
    .sub-telemetry {{ font-size: 10px; color: var(--txt-muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .seg-group {{ display: flex; align-items: center; gap: 3px; padding: 3px; border-radius: 11px; background: var(--surface-sub); border: 1px solid var(--border-hair); flex-shrink: 0; }}
    .seg-group .btn {{ border-color: transparent; background: transparent; padding: 4px 9px; border-radius: 8px; }}
    .seg-group .btn.active {{ background: var(--accent-soft); border-color: var(--border-strong); }}
    .ctrl-cluster {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
    .btn-report {{
      background: linear-gradient(135deg, rgba(20, 184, 166, 0.22), rgba(56, 189, 248, 0.18));
      border-color: var(--border-strong); color: var(--txt-main); font-weight: 650;
    }}
    /* Left Rail */
    .left-rail {{
      position: fixed; top: 70px; left: 12px; width: 44px; z-index: 30;
      border-radius: 14px; padding: 6px; display: flex; flex-direction: column; align-items: center; gap: 5px;
    }}
    .rail-btn {{ width: 32px; height: 32px; padding: 0; font-size: 13px; border-radius: 9px; }}
    .rail-sep {{ width: 24px; height: 1px; background: var(--border-hair); margin: 2px 0; }}
    /* Hover Probe */
    .hover-probe {{
      position: fixed; top: 70px; left: 66px; z-index: 25; border-radius: 11px;
      padding: 5px 11px; display: flex; align-items: center; gap: 8px; font-size: 10.5px;
      opacity: 0; pointer-events: none; transition: opacity 0.14s ease;
    }}
    /* PiP Minimap */
    .minimap-box {{
      position: fixed; bottom: 86px; left: 12px; width: 168px; z-index: 30;
      border-radius: 14px; padding: 8px; transition: opacity 0.2s ease;
    }}
    .mini-hdr {{ display: flex; justify-content: space-between; align-items: center; font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--txt-muted); margin-bottom: 5px; }}
    #miniCanvas {{ width: 150px; height: 94px; border-radius: 9px; display: block; cursor: crosshair; background: rgba(0,0,0,0.22); }}
    /* 20x Popover */
    .micro-pop {{
      position: fixed; bottom: 86px; left: 190px; width: 282px; z-index: 30;
      border-radius: 14px; padding: 9px; display: flex; align-items: center; gap: 10px;
    }}
    /* Right Precision Oncology Inspector */
    .right-dock {{
      position: fixed; top: 70px; right: 12px; bottom: 86px; width: 404px; z-index: 30;
      border-radius: 16px; display: flex; flex-direction: column; overflow: hidden;
      transition: transform 0.26s cubic-bezier(0.2, 0.8, 0.2, 1);
    }}
    .dock-tabs {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px;
      padding: 7px; border-bottom: 1px solid var(--border-hair); flex-shrink: 0;
    }}
    .dock-tabs .btn {{ padding: 6px 4px; font-size: 10.8px; border-radius: 9px; white-space: nowrap; }}
    .dock-pane {{ flex: 1; overflow-y: auto; padding: 11px 12px 14px; display: flex; flex-direction: column; gap: 10px; }}
    .dock-pane::-webkit-scrollbar {{ width: 4px; }}
    .dock-pane::-webkit-scrollbar-thumb {{ background: var(--border-hair); border-radius: 99px; }}
    .sec-hdr {{
      display: flex; align-items: center; justify-content: space-between;
      font-size: 9.8px; font-weight: 750; text-transform: uppercase; letter-spacing: 0.055em; color: var(--txt-muted);
    }}
    /* Polar Radar + Macro Axes */
    .radar-wrap {{
      display: grid; grid-template-columns: 204px 1fr; gap: 8px; align-items: center;
      padding: 8px; border-radius: 13px; background: var(--dial-bg); border: 1px solid var(--border-hair);
    }}
    .axis-stack {{ display: flex; flex-direction: column; gap: 5px; }}
    .axis-card {{
      padding: 5px 7px; border-radius: 8px; background: var(--surface-sub); border: 1px solid var(--border-hair);
      display: flex; flex-direction: column; gap: 2px;
    }}
    .axis-top {{ display: flex; justify-content: space-between; align-items: center; font-size: 9.5px; font-weight: 650; }}
    .axis-bar-bg {{ height: 4px; border-radius: 99px; background: rgba(148, 163, 184, 0.2); overflow: hidden; }}
    .axis-bar-fill {{ height: 100%; border-radius: 99px; }}
    .active-pw-banner {{
      padding: 6px 9px; border-radius: 10px; background: var(--accent-soft); border: 1px solid var(--border-strong);
      display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 10.5px;
    }}
    /* 16-Pathway Spectrum Rows */
    .pw-list {{ display: flex; flex-direction: column; gap: 3px; }}
    .pw-row {{
      display: grid; grid-template-columns: 28px 118px 1fr 44px 44px; align-items: center; gap: 5px;
      padding: 3.5px 6px; border-radius: 7px; cursor: pointer; font-size: 10px;
      border: 1px solid transparent; transition: background 0.12s ease;
    }}
    .pw-row:hover, .pw-row.selected {{ background: var(--surface-hover); border-color: var(--border-strong); }}
    .pw-code {{ font-size: 9px; font-weight: 700; padding: 1px 4px; border-radius: 4px; text-align: center; }}
    .pw-name {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--txt-sec); font-weight: 550; }}
    .div-track {{ position: relative; height: 7px; border-radius: 99px; background: rgba(148, 163, 184, 0.17); overflow: hidden; }}
    .div-zero {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--txt-dim); opacity: 0.65; }}
    .div-fill {{ position: absolute; top: 1px; bottom: 1px; border-radius: 99px; }}
    /* 12 Molecular Chips */
    .mol-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }}
    .mol-chip {{
      padding: 4px 6px; border-radius: 7px; background: var(--surface-sub); border: 1px solid var(--border-hair);
      display: flex; align-items: center; justify-content: space-between; font-size: 9.2px;
    }}
    /* Drug Prediction Cards */
    .drug-card {{
      width: 100%; text-align: left; padding: 7px 9px; border-radius: 10px; cursor: pointer;
      background: var(--surface-sub); border: 1px solid var(--border-hair);
      display: flex; flex-direction: column; gap: 4px; transition: all 0.14s ease; color: var(--txt-main);
    }}
    .drug-card:hover {{ border-color: var(--border-strong); background: var(--surface-hover); }}
    .dual-bar {{ display: grid; grid-template-columns: 28px 1fr 34px; align-items: center; gap: 5px; font-size: 9.2px; }}
    .bar-track {{ height: 5px; border-radius: 99px; background: rgba(148, 163, 184, 0.2); overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 99px; }}
    /* Zone Pills & Sliders */
    .zone-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
    .zone-pill {{
      padding: 6px 7px; border-radius: 10px; cursor: pointer; text-align: left;
      display: flex; flex-direction: column; gap: 2px; transition: all 0.14s ease;
    }}
    .zone-pill.off {{ opacity: 0.35; filter: grayscale(0.75); }}
    input[type="range"] {{
      -webkit-appearance: none; appearance: none; width: 100%; height: 4px;
      border-radius: 99px; background: rgba(148, 163, 184, 0.28); outline: none;
    }}
    input[type="range"]::-webkit-slider-thumb {{
      -webkit-appearance: none; appearance: none; width: 12px; height: 12px;
      border-radius: 50%; background: #ffffff; border: 2px solid var(--accent); cursor: pointer;
    }}
    .callout-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
    .callout-btn {{
      position: relative; padding: 0; border-radius: 9px; overflow: hidden; cursor: pointer;
      height: 62px; background: #000; border: 1.5px solid var(--border-hair); transition: transform 0.14s ease;
    }}
    .callout-btn:hover {{ transform: scale(1.03); }}
    .callout-btn img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .callout-cap {{
      position: absolute; inset: auto 0 0 0; padding: 2px 4px; font-size: 8.5px; color: #fff;
      background: linear-gradient(to top, rgba(0,0,0,0.86), transparent); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}
    /* Bottom Filmstrip */
    .film-bar {{
      position: fixed; bottom: 10px; left: 12px; right: 12px; height: 64px; z-index: 30;
      border-radius: 15px; padding: 0 12px; display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }}
    .film-scroll {{ display: flex; align-items: center; gap: 7px; overflow-x: auto; flex: 1; padding: 4px 0; }}
    .film-scroll::-webkit-scrollbar {{ display: none; }}
    .film-card {{
      flex-shrink: 0; display: flex; align-items: center; gap: 8px; padding: 5px 9px 5px 5px;
      border-radius: 11px; background: var(--surface-sub); border: 1px solid var(--border-hair);
      cursor: pointer; transition: all 0.16s ease; color: var(--txt-main); text-align: left;
    }}
    .film-card.active {{ border-color: var(--accent-bright); background: var(--accent-soft); transform: translateY(-1px); }}
    .film-card img {{ width: 44px; height: 36px; border-radius: 7px; object-fit: cover; background: rgba(0,0,0,0.2); }}
    .monument-strip {{ display: flex; align-items: center; gap: 10px; flex-shrink: 0; font-size: 10px; border-left: 1px solid var(--border-hair); padding-left: 12px; }}
    .mon-stat {{ display: flex; flex-direction: column; align-items: flex-end; line-height: 1.25; }}
    /* Modal & Clinical Report */
    .modal-backdrop {{
      position: fixed; inset: 0; z-index: 60; background: rgba(3, 7, 18, 0.72);
      backdrop-filter: blur(8px); display: flex; align-items: center; justify-content: center; padding: 20px;
    }}
    .report-sheet {{
      width: min(880px, 95vw); max-height: 90vh; overflow-y: auto; border-radius: 18px;
      background: var(--panel-elev); border: 1px solid var(--border-strong);
      box-shadow: 0 24px 68px rgba(0, 0, 0, 0.65); padding: 22px 26px; color: var(--txt-main);
    }}
    .rep-table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }}
    .rep-table th, .rep-table td {{ padding: 5px 8px; border-bottom: 1px solid var(--border-hair); text-align: left; }}
    .rep-table th {{ font-size: 9.5px; text-transform: uppercase; color: var(--txt-muted); letter-spacing: 0.04em; }}
    .hidden {{ display: none !important; }}
    @media print {{
      .stage-wrap > *:not(#reportModal) {{ display: none !important; }}
      #reportModal {{ position: static; background: #fff; padding: 0; backdrop-filter: none; }}
      .report-sheet {{ max-height: none; width: 100%; box-shadow: none; border: none; background: #fff; color: #0f172a; }}
      .no-print {{ display: none !important; }}
    }}
  </style>
</head>
<body>
  <div class="stage-wrap">
    <canvas id="mainCanvas"></canvas>

    <!-- 1. EXECUTIVE TELEMETRY TOP BAR -->
    <header class="glass top-bar">
      <div class="brand-cluster">
        <div class="crest mono"><span>PS</span><span>OMNI</span></div>
        <div class="title-stack">
          <div class="title-row">
            <span class="app-title" data-i18n="app_title">PathStrata-Omni Clinical Studio</span>
            <span class="ver-pill mono">v5.0</span>
            <span class="scale-pill mono" data-i18n="zero_omics_pill">ZERO-OMICS H&amp;E · 1.36 MiB</span>
            <span style="color:var(--txt-dim)">|</span>
            <span id="hudSlideId" class="mono" style="font-size:12px;font-weight:700"></span>
            <span id="hudBadge" class="resp-badge mono"></span>
          </div>
          <div id="hudSub" class="sub-telemetry mono"></div>
        </div>
      </div>

      <div class="seg-group">
        <button data-mode="single" class="btn active" data-i18n="mode_single">Single View</button>
        <button data-mode="split" class="btn" data-i18n="mode_split">Split Curtain</button>
        <button data-mode="quad" class="btn" data-i18n="mode_quad">2×2 Quad</button>
      </div>

      <div class="ctrl-cluster">
        <button id="btnReport" class="btn btn-report">
          <span>📋</span><span data-i18n="btn_report">Clinical Report</span>
        </button>
        <button id="btnLang" class="btn mono" style="font-weight:700">EN / 中文</button>
        <button id="btnTheme" class="btn" style="width:32px;padding:0" title="Switch Obsidian Dark / Clinical Daylight">🌙</button>
        <button id="btnExport" class="btn mono" title="Export High-Res PNG"><span>📷</span><span>PNG</span></button>
        <button id="btnToggleDock" class="btn"><span id="dockTxt" data-i18n="dock_hide">Hide Panel</span></button>
      </div>
    </header>

    <!-- 2. REAL-TIME SPATIAL & OMNI HOVER PROBE -->
    <div id="hoverProbe" class="glass hover-probe mono">
      <span id="probeDot" style="width:8px;height:8px;border-radius:50%;background:#14b8a6"></span>
      <span id="probeZone" style="font-weight:700"></span>
      <span style="color:var(--txt-dim)">|</span>
      <span id="probeHeat" style="color:var(--amber);font-weight:700"></span>
      <span style="color:var(--txt-dim)">|</span>
      <span id="probeXY" style="color:var(--txt-muted)"></span>
    </div>

    <!-- 3. LEFT OPTICAL TOOL RAIL -->
    <nav class="glass left-rail">
      <button id="toolPan" class="btn rail-btn active" data-i18n-title="tip_pan" title="Pan & Inspect">✋</button>
      <button id="toolLoupe" class="btn rail-btn" data-i18n-title="tip_loupe" title="2.8× Optical Loupe (L)">🔍</button>
      <button id="toolRuler" class="btn rail-btn" data-i18n-title="tip_ruler" title="Calibrated µm Ruler (M)">📏</button>
      <div class="rail-sep"></div>
      <button id="btnZIn" class="btn rail-btn mono" title="Zoom In">+</button>
      <div id="lblZoom" class="mono" style="font-size:9.5px;font-weight:700;color:var(--accent-bright)">1.0×</div>
      <button id="btnZOut" class="btn rail-btn mono" title="Zoom Out">−</button>
      <button id="btnRst" class="btn rail-btn" data-i18n-title="tip_reset" title="Reset Fit (R)">⟲</button>
      <div class="rail-sep"></div>
      <button id="toolMini" class="btn rail-btn active" data-i18n-title="tip_minimap" title="Navigator Minimap (N)">🗺️</button>
    </nav>

    <!-- 4. INTERACTIVE PiP ANATOMICAL NAVIGATOR -->
    <div id="minimapBox" class="glass minimap-box">
      <div class="mini-hdr mono">
        <span data-i18n="minimap_title">WSI Navigator</span>
        <span id="miniUseful" style="color:var(--emerald)"></span>
      </div>
      <canvas id="miniCanvas" width="150" height="94"></canvas>
    </div>

    <!-- 5. NATIVE 20x CELL MICROGRAPH POPOVER -->
    <div id="microPopover" class="glass micro-pop hidden">
      <img id="popImg" style="width:74px;height:74px;border-radius:10px;object-fit:cover;border:2px solid var(--accent-bright);flex-shrink:0" />
      <div style="min-width:0;flex:1">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span id="popLabel" style="font-size:11.5px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"></span>
          <button id="popClose" class="btn" style="padding:1px 6px;font-size:10px">✕</button>
        </div>
        <div id="popCoord" class="mono" style="font-size:9.5px;color:var(--txt-muted);margin-top:3px"></div>
        <div id="popScore" class="mono" style="font-size:11px;font-weight:700;color:var(--emerald);margin-top:3px"></div>
        <div style="font-size:9.5px;color:var(--cyan);margin-top:2px" data-i18n="pop_res">Native 20× (0.50 µm/px) · 112×112 µm</div>
      </div>
    </div>

    <!-- 6. 3-TAB RIGHT PRECISION ONCOLOGY & VIRTUAL MULTI-OMICS INSPECTOR -->
    <aside id="rightDock" class="glass right-dock">
      <div class="dock-tabs">
        <button data-tab="omics" class="tab-btn btn active" data-i18n="tab_omics">16-Pathway Omics</button>
        <button data-tab="drugs" class="tab-btn btn" data-i18n="tab_drugs">11-Drug &amp; Survival</button>
        <button data-tab="layers" class="tab-btn btn" data-i18n="tab_layers">Spatial Layers</button>
      </div>

      <!-- TAB 1: OMNI v3.0 16-PATHWAY VIRTUAL MULTI-OMICS PROFILE -->
      <div id="paneOmics" class="dock-pane">
        <div class="sec-hdr">
          <span data-i18n="sec_polar">Omni v3.0 Virtual Multi-Omics Rose (H&amp;E → 16 Pathways)</span>
          <span class="mono" style="color:var(--accent-bright)">n=13,129</span>
        </div>

        <div class="radar-wrap">
          <svg id="polarSvg" viewBox="0 0 210 210" width="200" height="200" style="display:block;overflow:visible"></svg>
          <div class="axis-stack">
            <div class="axis-card">
              <div class="axis-top"><span data-i18n="ax_imm" style="color:var(--emerald)">Immune &amp; TLS</span><span id="valAxImm" class="mono"></span></div>
              <div class="axis-bar-bg"><div id="barAxImm" class="axis-bar-fill" style="background:var(--emerald)"></div></div>
            </div>
            <div class="axis-card">
              <div class="axis-top"><span data-i18n="ax_str" style="color:var(--amber)">Stroma &amp; Vasc.</span><span id="valAxStr" class="mono"></span></div>
              <div class="axis-bar-bg"><div id="barAxStr" class="axis-bar-fill" style="background:var(--amber)"></div></div>
            </div>
            <div class="axis-card">
              <div class="axis-top"><span data-i18n="ax_lin" style="color:var(--cyan)">Lineage &amp; RTK</span><span id="valAxLin" class="mono"></span></div>
              <div class="axis-bar-bg"><div id="barAxLin" class="axis-bar-fill" style="background:var(--cyan)"></div></div>
            </div>
            <div class="axis-card">
              <div class="axis-top"><span data-i18n="ax_gen" style="color:var(--amethyst)">Cell Cycle &amp; HRD</span><span id="valAxGen" class="mono"></span></div>
              <div class="axis-bar-bg"><div id="barAxGen" class="axis-bar-fill" style="background:var(--amethyst)"></div></div>
            </div>
            <div style="font-size:9px;color:var(--txt-muted);display:flex;justify-content:space-between;padding:1px 2px" class="mono">
              <span>z_omni (32-D)</span>
              <span id="valZOmniRms" style="color:var(--accent-bright);font-weight:700"></span>
            </div>
          </div>
        </div>

        <!-- Active Selected Pathway Telemetry Banner -->
        <div id="pwDetailBanner" class="active-pw-banner">
          <div style="min-width:0">
            <div id="pwDetailTitle" style="font-weight:700;color:var(--txt-main)"></div>
            <div id="pwDetailGenes" class="mono" style="font-size:9.2px;color:var(--txt-muted);margin-top:1px"></div>
          </div>
          <div style="text-align:right;flex-shrink:0" class="mono">
            <div id="pwDetailZ" style="font-weight:800;font-size:11.5px"></div>
            <div id="pwDetailOof" style="font-size:8.8px;color:var(--txt-muted)"></div>
          </div>
        </div>

        <!-- 16-Pathway Diverging Z-Score Spectrum -->
        <div class="sec-hdr" style="margin-top:2px">
          <span data-i18n="sec_spectrum">16-Pathway Diverging Z-Score Spectrum</span>
          <span class="mono" style="font-size:8.8px" data-i18n="col_z_oof">Z-Score · OOF AUC</span>
        </div>
        <div id="pwSpectrumList" class="pw-list"></div>

        <!-- 12 Virtual Transcripts & Phosphoproteins -->
        <div class="sec-hdr" style="margin-top:2px">
          <span data-i18n="sec_mol12">Distilled Key Transcripts &amp; RPPA Proteins</span>
          <span class="mono" style="font-size:8.8px;color:var(--cyan)">686/686 P&lt;0.05</span>
        </div>
        <div id="molChipGrid" class="mol-grid mono"></div>
      </div>

      <!-- TAB 2: ALL-11 ONCOLOGY DRUGS & CALIBRATED SURVIVAL -->
      <div id="paneDrugs" class="dock-pane hidden">
        <div class="sec-hdr">
          <span data-i18n="sec_surv">Pan-Cancer Survival Prognostic Risk (n=9,752 + 3,584 Ext)</span>
          <span class="mono" style="color:var(--amber)">C=0.782 · HR 5.79×</span>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px">
          <div class="sub-card" style="padding:8px 10px">
            <div style="font-size:9.5px;color:var(--txt-muted)" data-i18n="lbl_os_haz">Overall Survival (OS) Log-Hazard</div>
            <div id="valSurvOs" class="mono" style="font-size:14px;font-weight:800;margin-top:2px"></div>
            <div id="lblSurvOsGrp" class="mono" style="font-size:9.2px;margin-top:2px"></div>
          </div>
          <div class="sub-card" style="padding:8px 10px">
            <div style="font-size:9.5px;color:var(--txt-muted)" data-i18n="lbl_pfi_haz">Progression-Free (PFI) Log-Hazard</div>
            <div id="valSurvPfi" class="mono" style="font-size:14px;font-weight:800;margin-top:2px"></div>
            <div id="lblSurvPfiGrp" class="mono" style="font-size:9.2px;margin-top:2px"></div>
          </div>
        </div>

        <div class="sec-hdr" style="margin-top:2px">
          <span data-i18n="sec_drugs11">11-Modality RECIST Dual ORR &amp; DCR Ranking</span>
          <span class="mono" style="color:var(--emerald)" data-i18n="lbl_click_focus">Click → Focus Zone</span>
        </div>
        <div id="drugPredList" style="display:flex;flex-direction:column;gap:6px"></div>
      </div>

      <!-- TAB 3: SPATIAL LAYERS, DIAGNOSTIC GATE & 20x MICROGRAPHS -->
      <div id="paneLayers" class="dock-pane hidden">
        <div class="sec-hdr">
          <span data-i18n="sec_presets">Mechanism Focus Presets</span>
          <span class="mono" style="color:var(--cyan)">1-CLICK</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px">
          <button data-mech="all" class="mech-btn btn active" data-i18n="mech_all">All 3 Zones</button>
          <button data-mech="ici" class="mech-btn btn" data-i18n="mech_ici">IO / Platinum</button>
          <button data-mech="targeted" class="mech-btn btn" data-i18n="mech_targeted">TKI / Alkyl.</button>
        </div>

        <div class="sec-hdr" style="margin-top:4px">
          <span data-i18n="sec_zones">3-Zone Anatomical Channels</span>
          <label style="display:flex;align-items:center;gap:5px;cursor:pointer;text-transform:none;color:var(--cyan)">
            <input id="chkOutlineOnly" type="checkbox" />
            <span data-i18n="lbl_outline">Contours Only</span>
          </label>
        </div>
        <div class="zone-grid">
          <button id="pillMargin" class="zone-pill" style="background:rgba(16,185,129,0.14);border:1px solid rgba(16,185,129,0.45);color:var(--emerald)">
            <span style="font-size:10px;font-weight:700" data-i18n="zone_margin">Invasive Margin</span>
            <span id="pctMargin" class="mono" style="font-size:10px"></span>
          </button>
          <button id="pillCore" class="zone-pill" style="background:rgba(244,63,94,0.14);border:1px solid rgba(244,63,94,0.45);color:var(--vermilion)">
            <span style="font-size:10px;font-weight:700" data-i18n="zone_core">Tumor Core</span>
            <span id="pctCore" class="mono" style="font-size:10px"></span>
          </button>
          <button id="pillTls" class="zone-pill" style="background:rgba(168,85,247,0.14);border:1px solid rgba(168,85,247,0.45);color:var(--amethyst)">
            <span style="font-size:10px;font-weight:700" data-i18n="zone_tls">TLS Lymphoid</span>
            <span id="pctTls" class="mono" style="font-size:10px"></span>
          </button>
        </div>

        <div class="sub-card" style="padding:8px 10px;display:flex;flex-direction:column;gap:6px;font-size:10.5px">
          <div style="display:flex;justify-content:space-between;color:var(--txt-muted)">
            <span data-i18n="lbl_dim">Dim Discarded Non-Diagnostic Glass/Necrosis</span>
            <span id="valDark" class="mono" style="color:var(--txt-main)">64%</span>
          </div>
          <input id="rngDark" type="range" min="0" max="90" value="64" />
          <div style="display:flex;justify-content:space-between;color:var(--txt-muted)">
            <span data-i18n="lbl_zone_alpha">3-Zone Anatomical Overlay Opacity</span>
            <span id="valZone" class="mono" style="color:var(--txt-main)">46%</span>
          </div>
          <input id="rngZone" type="range" min="0" max="100" value="46" />
        </div>

        <div class="sec-hdr" style="margin-top:4px">
          <span data-i18n="sec_heat">Continuous 60fps Omni Activation Field</span>
          <label style="display:flex;align-items:center;gap:5px;cursor:pointer;text-transform:none;color:var(--amber)">
            <input id="chkHeat" type="checkbox" checked />
            <span data-i18n="lbl_enable">Enabled</span>
          </label>
        </div>
        <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:4px">
          <button data-cmap="inferno" class="cmap-btn btn active mono" style="padding:4px 2px;font-size:9.5px">Inferno</button>
          <button data-cmap="magma" class="cmap-btn btn mono" style="padding:4px 2px;font-size:9.5px">Magma</button>
          <button data-cmap="viridis" class="cmap-btn btn mono" style="padding:4px 2px;font-size:9.5px">Viridis</button>
          <button data-cmap="turbo" class="cmap-btn btn mono" style="padding:4px 2px;font-size:9.5px">Turbo</button>
          <button data-cmap="contour" class="cmap-btn btn mono" style="padding:4px 2px;font-size:9.5px" data-i18n="cmap_contour">Iso</button>
        </div>

        <div class="sub-card" style="padding:8px 10px;display:flex;flex-direction:column;gap:6px;font-size:10.5px">
          <div style="display:flex;justify-content:space-between;color:var(--txt-muted)">
            <span data-i18n="lbl_heat_alpha">Activation Field Opacity</span>
            <span id="valHeat" class="mono" style="color:var(--txt-main)">56%</span>
          </div>
          <input id="rngHeat" type="range" min="0" max="100" value="56" />
          <div style="display:flex;justify-content:space-between;color:var(--txt-muted)">
            <span data-i18n="lbl_thresh">Hotspot Gate Threshold</span>
            <span id="valThresh" class="mono" style="color:var(--amber)">28%</span>
          </div>
          <input id="rngThresh" type="range" min="0" max="88" value="28" />
          <label style="display:flex;align-items:center;gap:7px;cursor:pointer;color:var(--txt-muted)">
            <input id="chkContours" type="checkbox" checked />
            <span data-i18n="lbl_iso">Topographic Iso-Contours (P50 / P75 / P90)</span>
          </label>
          <label style="display:flex;align-items:center;gap:7px;cursor:pointer;color:var(--txt-muted)">
            <input id="chkWindows" type="checkbox" checked />
            <span data-i18n="lbl_win">Overlay 64 × 20× Attention Windows</span>
          </label>
        </div>

        <div class="sec-hdr" style="margin-top:4px">
          <span data-i18n="sec_micro">Native 20× (0.50 µm/px) Micrographs</span>
          <span class="mono" style="color:var(--emerald)" data-i18n="lbl_click_loc">Click to Locate</span>
        </div>
        <div id="calloutGrid" class="callout-grid"></div>
      </div>
    </aside>

    <!-- 7. BOTTOM SLIDE FILMSTRIP + MONUMENT COHORT BENCHMARK RIBBON -->
    <footer class="glass film-bar">
      <div style="flex-shrink:0;border-right:1px solid var(--border-hair);padding-right:11px">
        <div style="font-size:9.5px;font-weight:750;text-transform:uppercase;letter-spacing:0.05em;color:var(--txt-muted)" data-i18n="film_title">Clinical Showcase WSIs</div>
        <div class="mono" style="font-size:9.5px;color:var(--accent-bright);margin-top:2px" data-i18n="film_sub">Click or ← / →</div>
      </div>
      <div id="filmstrip" class="film-scroll"></div>
      <div class="monument-strip mono">
        <div class="mon-stat">
          <span style="color:var(--txt-muted);font-size:8.8px" data-i18n="mon_scale_lbl">MULTI-SCALE ATLAS</span>
          <span style="color:var(--txt-main);font-weight:750">13,336 WSIs · 137.3M Cells</span>
        </div>
        <div class="mon-stat">
          <span style="color:var(--txt-muted);font-size:8.8px" data-i18n="mon_recist_lbl">11-DRUG RECIST (n=2,504)</span>
          <span style="color:var(--emerald);font-weight:750">ORR 0.698 (+13.6pp)</span>
        </div>
        <div class="mon-stat">
          <span style="color:var(--txt-muted);font-size:8.8px" data-i18n="mon_ext_lbl">LOCKED EXTERNAL (33 COHORTS)</span>
          <span style="color:var(--cyan);font-weight:750">OS C=0.656 · 0% Leak</span>
        </div>
      </div>
    </footer>

    <!-- 8. HOSPITAL STRUCTURED CLINICAL PATHOLOGY SIGN-OUT REPORT MODAL -->
    <div id="reportModal" class="modal-backdrop hidden">
      <div class="report-sheet">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;border-bottom:1.5px solid var(--border-strong);padding-bottom:12px;gap:12px">
          <div>
            <div class="mono" style="font-size:10px;font-weight:700;color:var(--accent-bright);letter-spacing:0.06em" data-i18n="rep_kicker">PATHSTRATA-OMNI v3.0 · COMPUTATIONAL PATHOLOGY &amp; VIRTUAL MULTI-OMICS SIGN-OUT</div>
            <div id="repTitle" style="font-size:18px;font-weight:800;margin-top:3px"></div>
            <div id="repMeta" class="mono" style="font-size:10.5px;color:var(--txt-muted);margin-top:3px"></div>
          </div>
          <div class="no-print" style="display:flex;gap:6px;flex-shrink:0">
            <button id="btnPrintRep" class="btn btn-report"><span>🖨️</span><span data-i18n="btn_print">Print / PDF</span></button>
            <button id="btnJsonRep" class="btn mono"><span>⬇</span><span>JSON</span></button>
            <button id="btnCloseRep" class="btn">✕</button>
          </div>
        </div>
        <div id="repBody" style="margin-top:14px;display:flex;flex-direction:column;gap:14px"></div>
      </div>
    </div>
  </div>

  <script>
    const PAYLOAD = {data_json};
    const SLIDES = PAYLOAD.slides;
    const MODEL = PAYLOAD.model;
    const PATHWAYS = PAYLOAD.pathways;

    const I18N = {{
      en: {{
        app_title: "PathStrata-Omni Clinical Studio",
        zero_omics_pill: "ZERO-OMICS H&E · 1.36 MiB",
        mode_single: "Single View", mode_split: "Split Curtain", mode_quad: "2×2 Quad",
        btn_report: "Clinical Report", dock_hide: "Hide Panel", dock_show: "Inspector",
        tip_pan: "Pan & Inspect", tip_loupe: "2.8× Optical Loupe (L)", tip_ruler: "Calibrated µm Ruler (M)",
        tip_reset: "Reset Fit (R)", tip_minimap: "Navigator Minimap (N)",
        minimap_title: "WSI Navigator", pop_res: "Native 20× (0.50 µm/px) · 112×112 µm",
        tab_omics: "16-Pathway Omics", tab_drugs: "11-Drug & Survival", tab_layers: "Spatial Layers",
        sec_polar: "Virtual Multi-Omics Rose (H&E → 16 Pathways)",
        ax_imm: "Immune & TLS", ax_str: "Stroma & Vasc.", ax_lin: "Lineage & RTK", ax_gen: "Cell Cycle & HRD",
        sec_spectrum: "16-Pathway Diverging Z-Score Spectrum", col_z_oof: "Z-Score · OOF AUC",
        sec_mol12: "Distilled Key Transcripts & RPPA Proteins",
        sec_surv: "Pan-Cancer Survival Prognostic Risk (n=9,752 + 3,584 Ext)",
        lbl_os_haz: "Overall Survival (OS) Log-Hazard", lbl_pfi_haz: "Progression-Free (PFI) Log-Hazard",
        sec_drugs11: "11-Modality RECIST Dual ORR & DCR Ranking", lbl_click_focus: "Click → Focus Zone",
        sec_presets: "Mechanism Focus Presets", mech_all: "All 3 Zones", mech_ici: "IO / Platinum", mech_targeted: "TKI / Alkyl.",
        sec_zones: "3-Zone Anatomical Channels", lbl_outline: "Contours Only",
        zone_margin: "Invasive Margin", zone_core: "Tumor Core", zone_tls: "TLS Lymphoid",
        zone_disc: "Discarded Non-Diagnostic",
        lbl_dim: "Dim Discarded Non-Diagnostic Glass/Necrosis", lbl_zone_alpha: "3-Zone Anatomical Overlay Opacity",
        sec_heat: "Continuous 60fps Omni Activation Field", lbl_enable: "Enabled", cmap_contour: "Iso",
        lbl_heat_alpha: "Activation Field Opacity", lbl_thresh: "Hotspot Gate Threshold",
        lbl_iso: "Topographic Iso-Contours (P50 / P75 / P90)", lbl_win: "Overlay 64 × 20× Attention Windows",
        sec_micro: "Native 20× (0.50 µm/px) Micrographs", lbl_click_loc: "Click to Locate",
        film_title: "Clinical Showcase WSIs", film_sub: "Click or ← / →",
        mon_scale_lbl: "MULTI-SCALE ATLAS", mon_recist_lbl: "11-DRUG RECIST (n=2,504)", mon_ext_lbl: "LOCKED EXTERNAL (33 COHORTS)",
        badge_resp: "CR/PR Responder", badge_nonresp: "SD/PD Non-Responder",
        curtain_l: "Raw Brightfield H&E", curtain_r: "Studio v5.0 Spatial AI",
        quad_1: "1 · Raw Native H&E", quad_2: "2 · 7-Comp Gate & 3-Zone Anatomy",
        quad_3: "3 · Omni v3.0 Activation Field", quad_4: "4 · Fused Multi-Scale Synthesis",
        loupe_tag: "2.8× OPTICAL LOUPE",
        rep_kicker: "PATHSTRATA-OMNI v3.0 · COMPUTATIONAL PATHOLOGY & VIRTUAL MULTI-OMICS SIGN-OUT",
        btn_print: "Print / PDF",
      }},
      zh: {{
        app_title: "PathStrata-Omni 临床病理决策工作站",
        zero_omics_pill: "纯 H&E 零组学推理 · 1.36 MiB",
        mode_single: "单屏沉浸", mode_split: "直拖卷帘", mode_quad: "四联同步",
        btn_report: "临床病理报告", dock_hide: "收起面板", dock_show: "展开面板",
        tip_pan: "平移与探针检视", tip_loupe: "2.8× 光学放大镜 (L)", tip_ruler: "真实 µm 测距尺 (M)",
        tip_reset: "复位全景视角 (R)", tip_minimap: "开关全景导航图 (N)",
        minimap_title: "全片解剖导航", pop_res: "原生 20× (0.50 µm/px) · 112×112 µm",
        tab_omics: "16 通路虚拟多组学", tab_drugs: "11 类药效与生存", tab_layers: "空间分层与质控",
        sec_polar: "Omni v3.0 虚拟多组学玫瑰图谱 (纯 H&E → 16 通路)",
        ax_imm: "免疫与三级淋巴", ax_str: "基质与血管缺氧", ax_lin: "激素谱系与受体", ax_gen: "细胞周期与修复",
        sec_spectrum: "16 条核心分子通路双向 Z 分数谱", col_z_oof: "Z 分值 · 验证 AUC",
        sec_mol12: "H&E 蒸馏关键转录本与磷酸化蛋白",
        sec_surv: "泛癌种生存风险评估 (9,752 训练 + 3,584 外部验证)",
        lbl_os_haz: "总生存期 (OS) 对数风险指数", lbl_pfi_haz: "无进展生存 (PFI) 对数风险指数",
        sec_drugs11: "11 大肿瘤治疗模态 ORR 与 DCR 双指标排序", lbl_click_focus: "点击 → 聚焦驱动区",
        sec_presets: "作用机制空间聚焦预设", mech_all: "全景三区", mech_ici: "免疫 / 铂类", mech_targeted: "靶向 / 烷化",
        sec_zones: "解剖三区独立通道", lbl_outline: "仅显示轮廓",
        zone_margin: "浸润前沿带", zone_core: "肿瘤核心区", zone_tls: "TLS 淋巴热点",
        zone_disc: "已剔除非诊断区",
        lbl_dim: "压暗非诊断区（玻片背景/坏死/折叠）", lbl_zone_alpha: "三区解剖图层透明度",
        sec_heat: "实时 60fps Omni 空间激活场", lbl_enable: "开启", cmap_contour: "等高线",
        lbl_heat_alpha: "激活场叠加透明度", lbl_thresh: "高活性热点截断阈值",
        lbl_iso: "地形等高线叠加 (P50 / P75 / P90)", lbl_win: "显示 64 个 20× 采样视野框",
        sec_micro: "原生 20× (0.50 µm/px) 细胞微图", lbl_click_loc: "点击定位",
        film_title: "真实临床全片队列", film_sub: "点击或 ← / → 切换",
        mon_scale_lbl: "四尺度训练验证底座", mon_recist_lbl: "11 类药效 RECIST (2,504 例)", mon_ext_lbl: "独立外部验证 (33 队列)",
        badge_resp: "CR/PR 治疗缓解", badge_nonresp: "SD/PD 未缓解",
        curtain_l: "原始明场 H&E 全片", curtain_r: "PathStrata-Omni v3.0 分层",
        quad_1: "1 · 原始高清 H&E", quad_2: "2 · 七分区质控与三区解剖",
        quad_3: "3 · Omni v3.0 空间激活场", quad_4: "4 · 多模态全景融合视图",
        loupe_tag: "2.8× 光学放大镜",
        rep_kicker: "PATHSTRATA-OMNI v3.0 · 数字病理空间解构与虚拟多组学辅助报告",
        btn_print: "打印 / 导出 PDF",
      }},
    }};

    const GROUP_COLORS = {{
      immune: "#10b981",
      stroma: "#f59e0b",
      lineage: "#38bdf8",
      genome: "#a855f7",
    }};

    let lang = "en";
    let lightTheme = false;
    let curIdx = 0;
    let activeTab = "omics";
    let viewMode = "split";
    let selectedPwIdx = 0;
    let zoom = 1.0, panX = 0, panY = 0;
    let splitFrac = 0.48;
    let loupeOn = false, rulerOn = false, dockOpen = true, minimapOn = true;
    let showMargin = true, showCore = true, showTls = true;
    let cmapName = "inferno";
    let activeCallout = null;
    let mouseX = -999, mouseY = -999;
    let draggingSplit = false, draggingPan = false, draggingRuler = false, draggingMini = false;
    let dragSX = 0, dragSY = 0;
    let rulerStart = null, rulerEnd = null;

    function t(k) {{ return I18N[lang][k] ?? k; }}

    function makeLUT(stops) {{
      const lut = new Uint8Array(256 * 3);
      for (let i = 0; i < 256; i++) {{
        const p = i / 255;
        let a = stops[0], b = stops[stops.length - 1];
        for (let k = 0; k < stops.length - 1; k++) {{
          if (p >= stops[k][0] && p <= stops[k + 1][0]) {{ a = stops[k]; b = stops[k + 1]; break; }}
        }}
        const f = b[0] === a[0] ? 0 : (p - a[0]) / (b[0] - a[0]);
        lut[i * 3] = Math.round(a[1] + (b[1] - a[1]) * f);
        lut[i * 3 + 1] = Math.round(a[2] + (b[2] - a[2]) * f);
        lut[i * 3 + 2] = Math.round(a[3] + (b[3] - a[3]) * f);
      }}
      return lut;
    }}
    const LUTS = {{
      inferno: makeLUT([[0,0,0,4],[0.25,87,16,110],[0.5,187,55,84],[0.75,249,142,9],[1,252,255,164]]),
      magma:   makeLUT([[0,0,0,4],[0.25,81,18,124],[0.5,183,55,121],[0.75,252,137,97],[1,252,253,191]]),
      viridis: makeLUT([[0,68,1,84],[0.25,59,82,139],[0.5,33,145,140],[0.75,94,201,98],[1,253,231,37]]),
      turbo:   makeLUT([[0,48,18,59],[0.25,40,188,235],[0.5,164,252,60],[0.75,251,126,33],[1,122,4,3]]),
      contour: makeLUT([[0,0,0,0],[1,0,0,0]]),
    }};

    const cache = SLIDES.map(() => ({{ ready: false }}));
    const canvas = document.getElementById("mainCanvas");
    const ctx = canvas.getContext("2d");
    const miniCanvas = document.getElementById("miniCanvas");
    const mctx = miniCanvas.getContext("2d");

    function fmtSigned(v, digits = 2) {{
      return (v >= 0 ? "+" : "") + Number(v).toFixed(digits);
    }}

    function renderPolarRose(s) {{
      const svg = document.getElementById("polarSvg");
      const cx = 105, cy = 105, rMin = 20, rZero = 52, rMax = 84, rLbl = 96;
      const n = PATHWAYS.length;
      const step = (Math.PI * 2) / n;
      let html = "";

      // Concentric calibrated rings (-2σ, 0σ, +2σ)
      [rMin, rZero, rMax].forEach((r, idx) => {{
        const stroke = idx === 1 ? "var(--dial-zero)" : "var(--dial-ring)";
        const dash = idx === 1 ? "3,2" : "none";
        html += `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="none" stroke="${{stroke}}" stroke-width="${{idx === 1 ? 1.2 : 0.8}}" stroke-dasharray="${{dash}}" />`;
      }});

      // 16 Nightingale rose wedges + spoke labels
      for (let i = 0; i < n; i++) {{
        const pw = PATHWAYS[i];
        const z = Math.max(-2.6, Math.min(2.6, s.m16[i]));
        const rVal = rZero + (z / 2.6) * (rMax - rZero);
        const a0 = -Math.PI / 2 + i * step + 0.035;
        const a1 = -Math.PI / 2 + (i + 1) * step - 0.035;
        const am = (a0 + a1) / 2;
        const col = GROUP_COLORS[pw.group];
        const rIn = Math.min(rZero, rVal);
        const rOut = Math.max(rZero, rVal);

        const x0i = cx + rIn * Math.cos(a0), y0i = cy + rIn * Math.sin(a0);
        const x0o = cx + rOut * Math.cos(a0), y0o = cy + rOut * Math.sin(a0);
        const x1o = cx + rOut * Math.cos(a1), y1o = cy + rOut * Math.sin(a1);
        const x1i = cx + rIn * Math.cos(a1), y1i = cy + rIn * Math.sin(a1);

        const isSel = i === selectedPwIdx;
        const fillOp = z >= 0 ? (isSel ? 0.88 : 0.66) : (isSel ? 0.48 : 0.28);
        const dPath = `M ${{x0i.toFixed(1)}} ${{y0i.toFixed(1)}} L ${{x0o.toFixed(1)}} ${{y0o.toFixed(1)}} A ${{rOut.toFixed(1)}} ${{rOut.toFixed(1)}} 0 0 1 ${{x1o.toFixed(1)}} ${{y1o.toFixed(1)}} L ${{x1i.toFixed(1)}} ${{y1i.toFixed(1)}} A ${{rIn.toFixed(1)}} ${{rIn.toFixed(1)}} 0 0 0 ${{x0i.toFixed(1)}} ${{y0i.toFixed(1)}} Z`;

        html += `<path data-pw="${{i}}" d="${{dPath}}" fill="${{col}}" fill-opacity="${{fillOp}}" stroke="${{isSel ? '#ffffff' : col}}" stroke-width="${{isSel ? 1.6 : 0.9}}" style="cursor:pointer" />`;

        const lx = cx + rLbl * Math.cos(am), ly = cy + rLbl * Math.sin(am);
        html += `<text data-pw="${{i}}" x="${{lx.toFixed(1)}}" y="${{(ly + 3).toFixed(1)}}" text-anchor="middle" fill="${{isSel ? 'var(--txt-main)' : 'var(--txt-muted)'}}" font-size="${{isSel ? '8.6' : '7.8'}}" font-weight="${{isSel ? '800' : '650'}}" class="mono" style="cursor:pointer">${{pw.code}}</text>`;
      }}

      // Center core emblem
      html += `<circle cx="${{cx}}" cy="${{cy}}" r="${{rMin - 2}}" fill="var(--panel-elev)" stroke="var(--border-hair)" stroke-width="1" />`;
      html += `<text x="${{cx}}" y="${{cy - 2}}" text-anchor="middle" fill="var(--accent-bright)" font-size="8.2" font-weight="800" class="mono">OMNI</text>`;
      html += `<text x="${{cx}}" y="${{cy + 8}}" text-anchor="middle" fill="var(--txt-muted)" font-size="7.2" font-weight="700" class="mono">16-MOD</text>`;

      svg.innerHTML = html;
      svg.querySelectorAll("[data-pw]").forEach(el => {{
        el.onclick = () => {{ selectedPwIdx = Number(el.getAttribute("data-pw")); updateOmicsPane(); }};
      }});
    }}

    function updateOmicsPane() {{
      const s = SLIDES[curIdx];
      renderPolarRose(s);

      // 4 Macro axes
      const axes = [
        ["valAxImm", "barAxImm", s.z_omni.immune_tls_axis],
        ["valAxStr", "barAxStr", s.z_omni.stromal_vascular_axis],
        ["valAxLin", "barAxLin", s.z_omni.lineage_signaling_axis],
        ["valAxGen", "barAxGen", s.z_omni.proliferation_genome_axis],
      ];
      axes.forEach(([vId, bId, val]) => {{
        document.getElementById(vId).textContent = fmtSigned(val, 2) + "σ";
        const pct = Math.max(6, Math.min(98, Math.round(50 + (val / 2.5) * 48)));
        document.getElementById(bId).style.width = pct + "%";
      }});
      document.getElementById("valZOmniRms").textContent = "RMS " + s.z_omni.rms_activation.toFixed(2);

      // Selected pathway banner
      const spw = PATHWAYS[selectedPwIdx];
      const sz = s.m16[selectedPwIdx];
      document.getElementById("pwDetailTitle").textContent = `${{spw.code}} · ${{lang === "en" ? spw.en : spw.zh}}`;
      document.getElementById("pwDetailGenes").textContent = spw.genes;
      const zEl = document.getElementById("pwDetailZ");
      zEl.textContent = fmtSigned(sz, 2) + " σ";
      zEl.style.color = sz >= 0 ? "var(--emerald)" : "var(--sapphire)";
      document.getElementById("pwDetailOof").textContent = `OOF AUC ${{spw.oof_auroc.toFixed(3)}} · ρ=${{spw.oof_rho.toFixed(2)}}`;

      // 16-Pathway diverging spectrum
      const list = document.getElementById("pwSpectrumList");
      list.innerHTML = "";
      PATHWAYS.forEach((pw, idx) => {{
        const z = s.m16[idx];
        const col = GROUP_COLORS[pw.group];
        const spanPct = Math.min(49, Math.abs(z) / 2.8 * 49);
        const leftPct = z >= 0 ? 50 : (50 - spanPct);
        const barColor = z >= 0 ? col : "var(--sapphire)";
        const row = document.createElement("div");
        row.className = "pw-row" + (idx === selectedPwIdx ? " selected" : "");
        row.innerHTML = `
          <span class="pw-code mono" style="background:${{col}}22;color:${{col}};border:1px solid ${{col}}55">${{pw.code}}</span>
          <span class="pw-name">${{lang === "en" ? pw.en : pw.zh}}</span>
          <div class="div-track">
            <div class="div-zero"></div>
            <div class="div-fill" style="left:${{leftPct.toFixed(1)}}%;width:${{Math.max(2, spanPct).toFixed(1)}}%;background:${{barColor}}"></div>
          </div>
          <span class="mono" style="text-align:right;font-weight:700;color:${{z >= 0 ? 'var(--emerald)' : 'var(--sapphire)'}}">${{fmtSigned(z, 2)}}</span>
          <span class="mono" style="text-align:right;color:var(--txt-dim);font-size:9px">${{pw.oof_auroc.toFixed(2)}}</span>
        `;
        row.onclick = () => {{ selectedPwIdx = idx; updateOmicsPane(); }};
        list.appendChild(row);
      }});

      // 12 Key Molecular Chips
      const mGrid = document.getElementById("molChipGrid");
      mGrid.innerHTML = "";
      s.mol_markers.forEach(mk => {{
        const shortName = mk.name.replace("RNA:", "").replace("RPPA:", "p-");
        const isPos = mk.val >= 0;
        const chip = document.createElement("div");
        chip.className = "mol-chip";
        chip.innerHTML = `<span style="color:var(--txt-sec);font-weight:600;overflow:hidden;text-overflow:ellipsis">${{shortName}}</span>
          <span style="font-weight:700;color:${{isPos ? 'var(--emerald)' : 'var(--sapphire)'}}">${{fmtSigned(mk.val, 1)}}</span>`;
        mGrid.appendChild(chip);
      }});
    }}

    function updateDrugsAndSurvPane() {{
      const s = SLIDES[curIdx];
      const osEl = document.getElementById("valSurvOs");
      osEl.textContent = fmtSigned(s.surv_os, 3);
      osEl.style.color = s.surv_os > 0.2 ? "var(--vermilion)" : "var(--emerald)";
      document.getElementById("lblSurvOsGrp").textContent = `${{s.surv_os_grp}} (H&E: ${{fmtSigned(s.surv_os_he, 2)}})`;
      document.getElementById("lblSurvOsGrp").style.color = "var(--txt-muted)";

      const pfiEl = document.getElementById("valSurvPfi");
      pfiEl.textContent = fmtSigned(s.surv_pfi, 3);
      pfiEl.style.color = s.surv_pfi > 0.2 ? "var(--amber)" : "var(--emerald)";
      document.getElementById("lblSurvPfiGrp").textContent = `${{s.surv_pfi_grp}} (H&E: ${{fmtSigned(s.surv_pfi_he, 2)}})`;
      document.getElementById("lblSurvPfiGrp").style.color = "var(--txt-muted)";

      const dList = document.getElementById("drugPredList");
      dList.innerHTML = "";
      s.predictions.forEach(dp => {{
        const pOrr = Math.round(dp.orr * 100);
        const pDcr = Math.round(dp.dcr * 100);
        const colOrr = pOrr >= 60 ? "var(--emerald)" : (pOrr >= 42 ? "var(--cyan)" : "var(--amber)");
        const card = document.createElement("button");
        card.className = "drug-card";
        card.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:10.8px">
            <span style="font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding-right:6px">${{lang === "en" ? dp.en : dp.zh}}</span>
            <span class="mono" style="font-size:9.5px;color:${{colOrr}};font-weight:750;flex-shrink:0">${{dp.tier.split(" ")[0].toUpperCase()}}</span>
          </div>
          <div class="dual-bar mono">
            <span style="color:var(--txt-muted)">ORR</span>
            <div class="bar-track"><div class="bar-fill" style="width:${{pOrr}}%;background:${{colOrr}}"></div></div>
            <span style="text-align:right;font-weight:700;color:${{colOrr}}">${{pOrr}}%</span>
          </div>
          <div class="dual-bar mono">
            <span style="color:var(--txt-dim)">DCR</span>
            <div class="bar-track"><div class="bar-fill" style="width:${{pDcr}}%;background:var(--sapphire)"></div></div>
            <span style="text-align:right;color:var(--txt-sec)">${{pDcr}}%</span>
          </div>
          <div class="mono" style="display:flex;justify-content:space-between;font-size:9px;color:var(--txt-muted)">
            <span>${{lang === "en" ? dp.zone_en : dp.zone_zh}}</span>
            <span style="color:var(--accent-bright)">${{lang === "en" ? "Focus →" : "聚焦驱动区 →"}}</span>
          </div>
        `;
        card.onclick = () => {{
          document.querySelector(`.mech-btn[data-mech="${{dp.focus}}"]`).click();
          if (viewMode === "quad") document.querySelector('[data-mode="single"]').click();
        }};
        dList.appendChild(card);
      }});
    }}

    function buildReportModal() {{
      const s = SLIDES[curIdx];
      document.getElementById("repTitle").textContent =
        lang === "en"
          ? `Patient Case ${{s.id}} (${{s.project}}) — Precision Spatial & Virtual Multi-Omics Report`
          : `患者病例 ${{s.id}} (${{s.project}}) — 空间解构与 16 通路虚拟多组学临床报告`;
      document.getElementById("repMeta").textContent =
        `Model: PathStrata-Omni v3.0 · SHA-256: ${{MODEL.weights_sha256.slice(0, 16)}}… · 7-Compartment Gate: ${{s.seg_ms}} ms · Retained Tissue: ${{s.useful_pct}}% (Discarded ${{s.rejected_pct}}%)`;

      const topDrugs = s.predictions.slice(0, 5).map(d => `
        <tr>
          <td style="font-weight:600">${{lang === "en" ? d.en : d.zh}}</td>
          <td class="mono" style="font-weight:700;color:var(--emerald)">${{(d.orr * 100).toFixed(1)}}%</td>
          <td class="mono">${{(d.dcr * 100).toFixed(1)}}%</td>
          <td>${{lang === "en" ? d.zone_en : d.zone_zh}}</td>
        </tr>`).join("");

      const pwRows = PATHWAYS.map((pw, idx) => `
        <tr>
          <td class="mono" style="font-weight:700">${{pw.code}}</td>
          <td>${{lang === "en" ? pw.en : pw.zh}}</td>
          <td class="mono" style="color:var(--txt-muted)">${{pw.genes}}</td>
          <td class="mono" style="font-weight:700;color:${{s.m16[idx] >= 0 ? 'var(--emerald)' : 'var(--sapphire)'}}">${{fmtSigned(s.m16[idx], 2)}} σ</td>
          <td class="mono">${{pw.oof_auroc.toFixed(3)}}</td>
        </tr>`).join("");

      document.getElementById("repBody").innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px" class="mono">
          <div class="sub-card" style="padding:8px 10px"><div style="font-size:9px;color:var(--txt-muted)">DIAGNOSTIC TISSUE</div><div style="font-size:14px;font-weight:800;color:var(--emerald);margin-top:2px">${{s.useful_pct}}% / ${{s.rejected_pct}}%</div></div>
          <div class="sub-card" style="padding:8px 10px"><div style="font-size:9px;color:var(--txt-muted)">3-ZONE (M / C / TLS)</div><div style="font-size:13px;font-weight:800;color:var(--cyan);margin-top:2px">${{s.margin_pct}}% · ${{s.core_pct}}% · ${{s.tls_pct}}%</div></div>
          <div class="sub-card" style="padding:8px 10px"><div style="font-size:9px;color:var(--txt-muted)">OS LOG-HAZARD</div><div style="font-size:14px;font-weight:800;color:var(--amber);margin-top:2px">${{fmtSigned(s.surv_os, 3)}} (${{s.surv_os_grp.split(" ")[0]}})</div></div>
          <div class="sub-card" style="padding:8px 10px"><div style="font-size:9px;color:var(--txt-muted)">IMMUNE/TLS OMNI</div><div style="font-size:14px;font-weight:800;color:var(--accent-bright);margin-top:2px">${{fmtSigned(s.z_omni.immune_tls_axis, 2)}} σ</div></div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:750;color:var(--accent-bright)">${{lang === "en" ? "1. Top Ranked Multi-Modality RECIST Regimens (Zero-Omics H&E Inference)" : "一、11 类肿瘤治疗模态优先推荐排序（纯 H&E 零组学推理）"}}</div>
          <table class="rep-table">
            <thead><tr><th>Modality</th><th>Pred. ORR</th><th>Pred. DCR</th><th>Primary Driving Spatial / Molecular Axis</th></tr></thead>
            <tbody>${{topDrugs}}</tbody>
          </table>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:750;color:var(--accent-bright)">${{lang === "en" ? "2. Complete 16-Pathway Virtual Multi-Omics Profile (Distilled from n=13,129 Multi-Omics Patients)" : "二、16 条核心虚拟多组学通路全景画像（蒸馏自 13,129 例多组学队列）"}}</div>
          <table class="rep-table">
            <thead><tr><th>ID</th><th>Pathway Module</th><th>Representative Biomarkers</th><th>Slide Z-Score</th><th>Pan-TCGA OOF AUC</th></tr></thead>
            <tbody>${{pwRows}}</tbody>
          </table>
        </div>
        <div style="font-size:10px;color:var(--txt-muted);line-height:1.5">
          ${{lang === "en"
            ? "Research-use clinical decision-support workstation validated across 13,336 WSIs (9,752 Pan-TCGA + 3,584 locked external patients across 33 cohorts) and >137.3M cells/spatial units. Final treatment selection requires board-certified pathologist review."
            : "本临床辅助决策工作站基于 13,336 例全切片（9,752 例泛癌种 TCGA + 33 个外部独立队列 3,584 例患者）及逾 1.37 亿单细胞/空间转录组单元验证；最终诊疗方案须经执业病理医师与临床 MDT 审核确认。"}}
        </div>
      `;
    }}

    function updateSlideText() {{
      const s = SLIDES[curIdx];
      document.getElementById("hudSlideId").textContent = `${{s.id}} · ${{s.project}}`;
      const badge = document.getElementById("hudBadge");
      badge.textContent = s.orr === 1 ? t("badge_resp") : t("badge_nonresp");
      badge.className = "resp-badge mono " + (s.orr === 1 ? "resp-yes" : "resp-no");
      document.getElementById("hudSub").textContent =
        `${{(s.width_px / 1000).toFixed(1)}}k×${{(s.height_px / 1000).toFixed(1)}}k px · Gate ${{s.seg_ms}}ms · Useful ${{s.useful_pct}}% (Discarded ${{s.rejected_pct}}%) · Δ(M−C) ${{fmtSigned(s.margin_minus_core, 3)}}`;
      document.getElementById("miniUseful").textContent = `${{s.useful_pct}}%`;
      document.getElementById("pctMargin").textContent = s.margin_pct + "%";
      document.getElementById("pctCore").textContent = s.core_pct + "%";
      document.getElementById("pctTls").textContent = s.tls_pct + "%";

      const grid = document.getElementById("calloutGrid");
      grid.innerHTML = "";
      s.callouts.forEach(c => {{
        const cName = lang === "en" ? c.label_en : c.label_zh;
        const bCol = c.zone === 0 ? "rgba(16,185,129,0.65)" : (c.zone === 1 ? "rgba(244,63,94,0.65)" : "rgba(168,85,247,0.65)");
        const el = document.createElement("button");
        el.className = "callout-btn";
        el.style.borderColor = bCol;
        el.innerHTML = `<img src="${{c.img}}" /><div class="callout-cap mono">${{cName}}</div>`;
        el.onclick = () => {{
          activeCallout = c;
          document.getElementById("popImg").src = c.img;
          document.getElementById("popLabel").textContent = cName;
          document.getElementById("popCoord").textContent = `Win #${{c.win_idx}} · (${{Math.round(c.pt[0] * s.width_px)}}, ${{Math.round(c.pt[1] * s.height_px)}}) px`;
          document.getElementById("popScore").textContent = `Omni Window Score: ${{fmtSigned(c.score, 3)}}`;
          document.getElementById("microPopover").classList.remove("hidden");
          render();
        }};
        grid.appendChild(el);
      }});

      updateOmicsPane();
      updateDrugsAndSurvPane();
      if (!document.getElementById("reportModal").classList.contains("hidden")) buildReportModal();
    }}

    function applyI18n() {{
      document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
      document.querySelectorAll("[data-i18n]").forEach(el => {{
        const key = el.getAttribute("data-i18n");
        if (I18N[lang][key]) el.textContent = I18N[lang][key];
      }});
      document.querySelectorAll("[data-i18n-title]").forEach(el => {{
        const key = el.getAttribute("data-i18n-title");
        if (I18N[lang][key]) el.title = I18N[lang][key];
      }});
      document.getElementById("dockTxt").textContent = dockOpen ? t("dock_hide") : t("dock_show");
      updateSlideText();
      render();
    }}

    function loadImg(src) {{
      return new Promise(res => {{ const im = new Image(); im.onload = () => res(im); im.src = src; }});
    }}

    async function ensureSlideLoaded(idx) {{
      if (cache[idx].ready) return;
      const s = SLIDES[idx];
      const [heImg, zImg, fImg] = await Promise.all([loadImg(s.he), loadImg(s.zone_tex), loadImg(s.field_tex)]);
      const zc = document.createElement("canvas"); zc.width = s.hd_w; zc.height = s.hd_h;
      const zctx = zc.getContext("2d"); zctx.drawImage(zImg, 0, 0);
      const zonePixels = zctx.getImageData(0, 0, s.hd_w, s.hd_h).data;

      const fc = document.createElement("canvas"); fc.width = s.hd_w; fc.height = s.hd_h;
      const fctx = fc.getContext("2d"); fctx.drawImage(fImg, 0, 0);
      const fieldPixels = fctx.getImageData(0, 0, s.hd_w, s.hd_h).data;

      const darkC = document.createElement("canvas"); darkC.width = s.hd_w; darkC.height = s.hd_h;
      const zoneC = document.createElement("canvas"); zoneC.width = s.hd_w; zoneC.height = s.hd_h;
      const heatC = document.createElement("canvas"); heatC.width = s.hd_w; heatC.height = s.hd_h;

      const dctx = darkC.getContext("2d");
      const dImg = dctx.createImageData(s.hd_w, s.hd_h);
      for (let i = 0; i < dImg.data.length; i += 4) {{
        dImg.data[i] = 5; dImg.data[i + 1] = 9; dImg.data[i + 2] = 20;
        dImg.data[i + 3] = 255 - fieldPixels[i];
      }}
      dctx.putImageData(dImg, 0, 0);
      cache[idx] = {{ ready: true, heImg, zonePixels, fieldPixels, darkC, zoneC, heatC }};
      rebuildDynamicTextures(idx);
    }}

    function rebuildDynamicTextures(idx) {{
      const c = cache[idx];
      if (!c || !c.ready) return;
      const s = SLIDES[idx];
      const outlineOnly = document.getElementById("chkOutlineOnly").checked;
      const showIso = document.getElementById("chkContours").checked;
      const threshVal = Math.round(Number(document.getElementById("rngThresh").value) * 2.55);
      const lut = LUTS[cmapName];

      const zctx = c.zoneC.getContext("2d");
      const zData = zctx.createImageData(s.hd_w, s.hd_h);
      const zp = c.zonePixels, zd = zData.data;
      for (let i = 0; i < zd.length; i += 4) {{
        const rm = zp[i], rc = zp[i + 1], rt = zp[i + 2];
        let r = 0, g = 0, b = 0, a = 0;
        if (showMargin && rm > 0) {{
          if (rm > 200) {{ r = 45; g = 212; b = 191; a = 245; }}
          else if (!outlineOnly) {{ r = 16; g = 185; b = 129; a = 126; }}
        }}
        if (showCore && rc > 0) {{
          if (rc > 200) {{ r = 251; g = 113; b = 133; a = 240; }}
          else if (!outlineOnly) {{ r = 244; g = 63; b = 94; a = 118; }}
        }}
        if (showTls && rt > 0) {{
          if (rt > 200) {{ r = 216; g = 180; b = 254; a = 255; }}
          else if (!outlineOnly) {{ r = 168; g = 85; b = 247; a = 158; }}
        }}
        zd[i] = r; zd[i + 1] = g; zd[i + 2] = b; zd[i + 3] = a;
      }}
      zctx.putImageData(zData, 0, 0);

      const hctx = c.heatC.getContext("2d");
      const hData = hctx.createImageData(s.hd_w, s.hd_h);
      const fp = c.fieldPixels, hd = hData.data;
      const isContourMode = cmapName === "contour";
      for (let i = 0; i < hd.length; i += 4) {{
        const hVal = fp[i + 1], iso = fp[i + 2];
        let r = 0, g = 0, b = 0, a = 0;
        if (!isContourMode && hVal > 0 && hVal >= threshVal) {{
          const ci = hVal * 3;
          r = lut[ci]; g = lut[ci + 1]; b = lut[ci + 2];
          const norm = (hVal - threshVal) / Math.max(1, 255 - threshVal);
          a = Math.round(54 + 196 * Math.pow(norm, 0.85));
        }}
        if (showIso && iso > 0) {{
          if (iso >= 220) {{ r = 255; g = 255; b = 255; a = 248; }}
          else if (iso >= 130) {{ r = 253; g = 224; b = 71; a = 222; }}
          else {{ r = 94; g = 234; b = 212; a = 180; }}
        }}
        hd[i] = r; hd[i + 1] = g; hd[i + 2] = b; hd[i + 3] = a;
      }}
      hctx.putImageData(hData, 0, 0);
    }}

    function viewportBox() {{
      const w = window.innerWidth, h = window.innerHeight;
      const leftPad = 68;
      const rightPad = dockOpen ? 426 : 18;
      return {{ x: leftPad, y: 68, w: Math.max(240, w - leftPad - rightPad), h: Math.max(220, h - 154) }};
    }}

    function slideRectInBox(box, s) {{
      const scale = Math.min(box.w / s.hd_w, box.h / s.hd_h) * 0.93 * zoom;
      const dw = s.hd_w * scale, dh = s.hd_h * scale;
      const dx = box.x + (box.w - dw) / 2 + panX;
      const dy = box.y + (box.h - dh) / 2 + panY;
      return {{ dx, dy, dw, dh, scale }};
    }}

    function drawSlideLayers(targetCtx, rect, idx, opts) {{
      const c = cache[idx];
      if (!c || !c.ready) return;
      const s = SLIDES[idx];
      const darkA = Number(document.getElementById("rngDark").value) / 100;
      const zoneA = Number(document.getElementById("rngZone").value) / 100;
      const heatA = Number(document.getElementById("rngHeat").value) / 100;
      const heatOn = document.getElementById("chkHeat").checked;
      const winOn = document.getElementById("chkWindows").checked;

      targetCtx.imageSmoothingEnabled = true;
      targetCtx.imageSmoothingQuality = "high";
      targetCtx.drawImage(c.heImg, rect.dx, rect.dy, rect.dw, rect.dh);

      if (opts.dim && darkA > 0) {{
        targetCtx.save(); targetCtx.globalAlpha = darkA;
        targetCtx.drawImage(c.darkC, rect.dx, rect.dy, rect.dw, rect.dh);
        targetCtx.restore();
      }}
      if (opts.zones && zoneA > 0) {{
        targetCtx.save(); targetCtx.globalAlpha = zoneA;
        targetCtx.drawImage(c.zoneC, rect.dx, rect.dy, rect.dw, rect.dh);
        targetCtx.restore();
      }}
      if (opts.heat && heatOn && heatA > 0) {{
        targetCtx.save(); targetCtx.globalAlpha = heatA;
        targetCtx.drawImage(c.heatC, rect.dx, rect.dy, rect.dw, rect.dh);
        targetCtx.restore();
      }}
      if (opts.windows && winOn) {{
        const boxSz = Math.max(5, Math.min(13, rect.dw * 0.015));
        for (let i = 0; i < s.pts.length; i++) {{
          const z = i < 24 ? 0 : (i < 48 ? 1 : 2);
          if ((z === 0 && !showMargin) || (z === 1 && !showCore) || (z === 2 && !showTls)) continue;
          const px = rect.dx + s.pts[i][0] * rect.dw;
          const py = rect.dy + s.pts[i][1] * rect.dh;
          targetCtx.strokeStyle = z === 0 ? "#2dd4bf" : (z === 1 ? "#fb7185" : "#d8b4fe");
          targetCtx.lineWidth = (activeCallout && activeCallout.win_idx === i) ? 2.6 : 1.05;
          targetCtx.strokeRect(px - boxSz / 2, py - boxSz / 2, boxSz, boxSz);
        }}
      }}
    }}

    function drawMinimap(box, rect) {{
      if (!minimapOn || !cache[curIdx].ready) return;
      const s = SLIDES[curIdx], c = cache[curIdx];
      const mw = miniCanvas.width, mh = miniCanvas.height;
      mctx.clearRect(0, 0, mw, mh);
      const sc = Math.min(mw / s.hd_w, mh / s.hd_h);
      const dw = s.hd_w * sc, dh = s.hd_h * sc;
      const ox = (mw - dw) / 2, oy = (mh - dh) / 2;
      mctx.drawImage(c.heImg, ox, oy, dw, dh);
      mctx.save(); mctx.globalAlpha = 0.54; mctx.drawImage(c.zoneC, ox, oy, dw, dh); mctx.restore();
      if (viewMode !== "quad") {{
        const vx0 = (box.x - rect.dx) / rect.dw, vy0 = (box.y - rect.dy) / rect.dh;
        const vx1 = (box.x + box.w - rect.dx) / rect.dw, vy1 = (box.y + box.h - rect.dy) / rect.dh;
        const rx = ox + Math.max(0, vx0) * dw, ry = oy + Math.max(0, vy0) * dh;
        const rw = (Math.min(1, vx1) - Math.max(0, vx0)) * dw, rh = (Math.min(1, vy1) - Math.max(0, vy0)) * dh;
        if (rw > 2 && rh > 2) {{
          mctx.strokeStyle = "#2dd4bf"; mctx.lineWidth = 1.6;
          mctx.strokeRect(rx, ry, rw, rh);
        }}
      }}
    }}

    function render(forExport = false) {{
      const dpr = window.devicePixelRatio || 1;
      const w = window.innerWidth, h = window.innerHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {{
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      }}
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (forExport) {{
        ctx.fillStyle = lightTheme ? "#eef3f9" : "#050811";
        ctx.fillRect(0, 0, w, h);
      }}
      if (!cache[curIdx].ready) return;

      const s = SLIDES[curIdx];
      const box = viewportBox();
      document.getElementById("lblZoom").textContent = zoom.toFixed(1) + "×";

      if (viewMode === "quad") {{
        const gap = 10, qw = (box.w - gap) / 2, qh = (box.h - gap) / 2;
        const panels = [
          {{ title: t("quad_1"), opts: {{ dim: false, zones: false, heat: false, windows: false }} }},
          {{ title: t("quad_2"), opts: {{ dim: true, zones: true, heat: false, windows: false }} }},
          {{ title: t("quad_3"), opts: {{ dim: true, zones: false, heat: true, windows: false }} }},
          {{ title: t("quad_4"), opts: {{ dim: true, zones: true, heat: true, windows: true }} }},
        ];
        panels.forEach((p, idx) => {{
          const px = box.x + (idx % 2) * (qw + gap);
          const py = box.y + Math.floor(idx / 2) * (qh + gap);
          ctx.save();
          ctx.beginPath(); ctx.roundRect(px, py, qw, qh, 13); ctx.clip();
          ctx.fillStyle = lightTheme ? "rgba(255,255,255,0.78)" : "rgba(8, 13, 25, 0.86)";
          ctx.fillRect(px, py, qw, qh);
          const sc = Math.min(qw / s.hd_w, qh / s.hd_h) * 0.90 * zoom;
          const dw = s.hd_w * sc, dh = s.hd_h * sc;
          const rect = {{ dx: px + (qw - dw) / 2 + panX * 0.5, dy: py + (qh - dh) / 2 + panY * 0.5, dw, dh }};
          drawSlideLayers(ctx, rect, curIdx, p.opts);
          ctx.fillStyle = "rgba(6, 10, 20, 0.82)";
          ctx.beginPath(); ctx.roundRect(px + 10, py + 10, 224, 23, 7); ctx.fill();
          ctx.fillStyle = "#f1f5f9"; ctx.font = "600 10.5px Inter, sans-serif";
          ctx.fillText(p.title, px + 18, py + 25);
          ctx.restore();
          ctx.strokeStyle = lightTheme ? "rgba(15,23,42,0.13)" : "rgba(255,255,255,0.11)";
          ctx.lineWidth = 1; ctx.beginPath(); ctx.roundRect(px, py, qw, qh, 13); ctx.stroke();
        }});
        drawMinimap(box, slideRectInBox(box, s));
        return;
      }}

      const rect = slideRectInBox(box, s);
      if (viewMode === "split") {{
        const splitX = box.x + splitFrac * box.w;
        ctx.save(); ctx.beginPath(); ctx.rect(box.x, box.y, Math.max(0, splitX - box.x), box.h); ctx.clip();
        drawSlideLayers(ctx, rect, curIdx, {{ dim: false, zones: false, heat: false, windows: false }});
        ctx.restore();
        ctx.save(); ctx.beginPath(); ctx.rect(splitX, box.y, Math.max(0, box.x + box.w - splitX), box.h); ctx.clip();
        drawSlideLayers(ctx, rect, curIdx, {{ dim: true, zones: true, heat: true, windows: true }});
        ctx.restore();

        ctx.strokeStyle = "#2dd4bf"; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(splitX, box.y + 8); ctx.lineTo(splitX, box.y + box.h - 8); ctx.stroke();
        const cy = box.y + box.h / 2;
        ctx.fillStyle = "#042f2e"; ctx.strokeStyle = "#2dd4bf"; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(splitX, cy, 15, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#5eead4"; ctx.font = "700 11px monospace"; ctx.textAlign = "center";
        ctx.fillText("⟨ ⟩", splitX, cy + 4); ctx.textAlign = "left";

        ctx.fillStyle = "rgba(6, 10, 20, 0.82)";
        ctx.beginPath(); ctx.roundRect(box.x + 12, box.y + 12, 148, 24, 7); ctx.fill();
        ctx.beginPath(); ctx.roundRect(box.x + box.w - 178, box.y + 12, 166, 24, 7); ctx.fill();
        ctx.fillStyle = "#e2e8f0"; ctx.font = "600 10.8px Inter, sans-serif";
        ctx.fillText(t("curtain_l"), box.x + 20, box.y + 28);
        ctx.fillStyle = "#5eead4";
        ctx.fillText(t("curtain_r"), box.x + box.w - 170, box.y + 28);
      }} else {{
        drawSlideLayers(ctx, rect, curIdx, {{ dim: true, zones: true, heat: true, windows: true }});
      }}

      // Calibrated Scale Bar
      const umPerHdPx = (s.width_px * s.native_mpp) / s.hd_w;
      const umPerScreenPx = umPerHdPx / (rect.dw / s.hd_w);
      const barPx = Math.max(46, Math.min(180, 2000 / umPerScreenPx));
      const actualUm = Math.round(barPx * umPerScreenPx);
      const scaleLbl = actualUm >= 1000 ? (actualUm / 1000).toFixed(1) + " mm" : actualUm + " µm";
      const sbX = box.x + box.w - barPx - 18, sbY = box.y + box.h - 22;
      ctx.fillStyle = "rgba(6,10,20,0.82)";
      ctx.beginPath(); ctx.roundRect(sbX - 10, sbY - 18, barPx + 20, 31, 8); ctx.fill();
      ctx.fillStyle = "#f1f5f9"; ctx.fillRect(sbX, sbY + 4, barPx, 3);
      ctx.fillRect(sbX, sbY, 2, 7); ctx.fillRect(sbX + barPx - 2, sbY, 2, 7);
      ctx.font = "600 10px monospace"; ctx.textAlign = "center";
      ctx.fillText(scaleLbl, sbX + barPx / 2, sbY - 3); ctx.textAlign = "left";

      // Ruler
      if (rulerStart && rulerEnd) {{
        const x1 = rect.dx + rulerStart[0] * rect.dw, y1 = rect.dy + rulerStart[1] * rect.dh;
        const x2 = rect.dx + rulerEnd[0] * rect.dw, y2 = rect.dy + rulerEnd[1] * rect.dh;
        const distUm = Math.hypot((rulerEnd[0] - rulerStart[0]) * s.width_px * s.native_mpp, (rulerEnd[1] - rulerStart[1]) * s.height_px * s.native_mpp);
        const distTxt = distUm >= 1000 ? (distUm / 1000).toFixed(2) + " mm" : Math.round(distUm) + " µm";
        ctx.strokeStyle = "#fde047"; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        const mx = (x1 + x2) / 2, my = (y1 + y2) / 2 - 12;
        ctx.fillStyle = "rgba(6,10,20,0.88)";
        ctx.beginPath(); ctx.roundRect(mx - 42, my - 13, 84, 20, 6); ctx.fill();
        ctx.fillStyle = "#fde047"; ctx.font = "700 10.5px monospace"; ctx.textAlign = "center";
        ctx.fillText(distTxt, mx, my + 1); ctx.textAlign = "left";
      }}

      // Optical 2.8x Loupe
      if (!forExport && loupeOn && mouseX > box.x && mouseX < box.x + box.w && mouseY > box.y && mouseY < box.y + box.h) {{
        const r = 80, mag = 2.8;
        ctx.save();
        ctx.beginPath(); ctx.arc(mouseX, mouseY, r, 0, Math.PI * 2); ctx.clip();
        ctx.fillStyle = lightTheme ? "#eef3f9" : "#050811";
        ctx.fillRect(mouseX - r, mouseY - r, r * 2, r * 2);
        drawSlideLayers(ctx, {{ dx: mouseX - (mouseX - rect.dx) * mag, dy: mouseY - (mouseY - rect.dy) * mag, dw: rect.dw * mag, dh: rect.dh * mag }}, curIdx, {{ dim: true, zones: true, heat: true, windows: true }});
        ctx.restore();
        ctx.strokeStyle = "#2dd4bf"; ctx.lineWidth = 2.4;
        ctx.beginPath(); ctx.arc(mouseX, mouseY, r, 0, Math.PI * 2); ctx.stroke();
      }}

      drawMinimap(box, rect);
    }}

    function updateHoverProbe(e) {{
      const probe = document.getElementById("hoverProbe");
      if (viewMode === "quad" || !cache[curIdx].ready) {{ probe.style.opacity = "0"; return; }}
      const s = SLIDES[curIdx], box = viewportBox(), rect = slideRectInBox(box, s);
      const nx = (e.clientX - rect.dx) / rect.dw, ny = (e.clientY - rect.dy) / rect.dh;
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) {{ probe.style.opacity = "0"; return; }}
      const px = Math.min(s.hd_w - 1, Math.max(0, Math.floor(nx * s.hd_w)));
      const py = Math.min(s.hd_h - 1, Math.max(0, Math.floor(ny * s.hd_h)));
      const off = (py * s.hd_w + px) * 4;
      const zp = cache[curIdx].zonePixels, fp = cache[curIdx].fieldPixels;
      let zLabel = t("zone_disc"), dotColor = "#64748b";
      if (zp[off + 2] > 0) {{ zLabel = t("zone_tls"); dotColor = "#a855f7"; }}
      else if (zp[off + 1] > 0) {{ zLabel = t("zone_core"); dotColor = "#f43f5e"; }}
      else if (zp[off] > 0) {{ zLabel = t("zone_margin"); dotColor = "#10b981"; }}
      const hPct = Math.round((fp[off + 1] / 255) * 100);
      const mmX = ((nx * s.width_px * s.native_mpp) / 1000).toFixed(1);
      const mmY = ((ny * s.height_px * s.native_mpp) / 1000).toFixed(1);
      document.getElementById("probeDot").style.background = dotColor;
      document.getElementById("probeZone").textContent = zLabel;
      document.getElementById("probeHeat").textContent = fp[off + 1] > 0 ? `Omni P${{hPct}}` : "—";
      document.getElementById("probeXY").textContent = `${{mmX}}, ${{mmY}} mm`;
      probe.style.opacity = "1";
    }}

    async function selectSlide(idx) {{
      curIdx = (idx + SLIDES.length) % SLIDES.length;
      activeCallout = null; rulerStart = null; rulerEnd = null;
      zoom = 1.0; panX = 0; panY = 0;
      document.getElementById("microPopover").classList.add("hidden");
      updateSlideText();
      document.querySelectorAll(".film-card").forEach((el, i) => el.classList.toggle("active", i === curIdx));
      await ensureSlideLoaded(curIdx);
      rebuildDynamicTextures(curIdx);
      render();
    }}

    // Filmstrip cards
    const film = document.getElementById("filmstrip");
    SLIDES.forEach((s, i) => {{
      const card = document.createElement("button");
      card.className = "film-card";
      card.innerHTML = `<img src="${{s.mini}}" />
        <div>
          <div class="mono" style="font-size:10.5px;font-weight:750">${{s.id.slice(5)}}</div>
          <div class="mono" style="font-size:9.2px;color:${{s.orr === 1 ? 'var(--emerald)' : 'var(--vermilion)'}}">${{s.project.replace("TCGA-", "")}} · ${{s.orr === 1 ? "CR/PR" : "SD/PD"}}</div>
        </div>`;
      card.onclick = () => selectSlide(i);
      film.appendChild(card);
    }});

    // Controls
    document.getElementById("btnLang").onclick = () => {{ lang = lang === "en" ? "zh" : "en"; applyI18n(); }};
    document.getElementById("btnTheme").onclick = () => {{
      lightTheme = !lightTheme;
      document.documentElement.classList.toggle("light", lightTheme);
      document.getElementById("btnTheme").textContent = lightTheme ? "☀️" : "🌙";
      render();
    }};
    document.getElementById("btnExport").onclick = () => {{
      render(true);
      const a = document.createElement("a");
      a.download = `PathStrata-Omni-v5-${{SLIDES[curIdx].id}}-${{viewMode}}.png`;
      a.href = canvas.toDataURL("image/png");
      a.click();
      render(false);
    }};
    document.getElementById("btnReport").onclick = () => {{
      buildReportModal();
      document.getElementById("reportModal").classList.remove("hidden");
    }};
    document.getElementById("btnCloseRep").onclick = () => document.getElementById("reportModal").classList.add("hidden");
    document.getElementById("btnPrintRep").onclick = () => window.print();
    document.getElementById("btnJsonRep").onclick = () => {{
      const s = SLIDES[curIdx];
      const blob = new Blob([JSON.stringify({{ model: MODEL, slide: s.id, project: s.project, z_omni: s.z_omni, m16: Object.fromEntries(PATHWAYS.map((p, i) => [p.key, s.m16[i]])), drug_predictions: s.predictions, survival: {{ os: s.surv_os, pfi: s.surv_pfi }} }}, null, 2)], {{ type: "application/json" }});
      const a = document.createElement("a");
      a.download = `${{s.id}}-pathstrata-omni-v3-report.json`;
      a.href = URL.createObjectURL(blob);
      a.click();
    }};
    document.getElementById("popClose").onclick = () => {{ activeCallout = null; document.getElementById("microPopover").classList.add("hidden"); render(); }};

    document.getElementById("btnToggleDock").onclick = () => {{
      dockOpen = !dockOpen;
      document.getElementById("rightDock").style.transform = dockOpen ? "translateX(0)" : "translateX(430px)";
      document.getElementById("dockTxt").textContent = dockOpen ? t("dock_hide") : t("dock_show");
      render();
    }};

    function setTab(tb) {{
      activeTab = tb;
      document.querySelectorAll(".tab-btn").forEach(x => x.classList.toggle("active", x.dataset.tab === tb));
      document.getElementById("paneOmics").classList.toggle("hidden", tb !== "omics");
      document.getElementById("paneDrugs").classList.toggle("hidden", tb !== "drugs");
      document.getElementById("paneLayers").classList.toggle("hidden", tb !== "layers");
    }}
    document.querySelectorAll(".tab-btn").forEach(b => b.onclick = () => setTab(b.dataset.tab));

    function setMode(m) {{
      viewMode = m;
      document.querySelectorAll("[data-mode]").forEach(x => x.classList.toggle("active", x.dataset.mode === m));
      render();
    }}
    document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => setMode(b.dataset.mode));

    function syncTools() {{
      document.getElementById("toolPan").classList.toggle("active", !loupeOn && !rulerOn);
      document.getElementById("toolLoupe").classList.toggle("active", loupeOn);
      document.getElementById("toolRuler").classList.toggle("active", rulerOn);
      document.getElementById("toolMini").classList.toggle("active", minimapOn);
    }}
    document.getElementById("toolPan").onclick = () => {{ loupeOn = false; rulerOn = false; syncTools(); render(); }};
    document.getElementById("toolLoupe").onclick = () => {{ loupeOn = !loupeOn; if (loupeOn) rulerOn = false; syncTools(); render(); }};
    document.getElementById("toolRuler").onclick = () => {{ rulerOn = !rulerOn; if (rulerOn) loupeOn = false; else {{ rulerStart = null; rulerEnd = null; }} syncTools(); render(); }};
    document.getElementById("toolMini").onclick = () => {{
      minimapOn = !minimapOn;
      document.getElementById("minimapBox").classList.toggle("hidden", !minimapOn);
      syncTools(); render();
    }};
    document.getElementById("btnZIn").onclick = () => {{ zoom = Math.min(5.5, zoom + 0.35); render(); }};
    document.getElementById("btnZOut").onclick = () => {{ zoom = Math.max(0.7, zoom - 0.35); render(); }};
    document.getElementById("btnRst").onclick = () => {{ zoom = 1.0; panX = 0; panY = 0; rulerStart = null; rulerEnd = null; render(); }};

    function syncZonePills() {{
      document.getElementById("pillMargin").classList.toggle("off", !showMargin);
      document.getElementById("pillCore").classList.toggle("off", !showCore);
      document.getElementById("pillTls").classList.toggle("off", !showTls);
    }}
    document.querySelectorAll(".mech-btn").forEach(b => b.onclick = () => {{
      const m = b.dataset.mech;
      document.querySelectorAll(".mech-btn").forEach(x => x.classList.toggle("active", x === b));
      if (m === "all") {{
        showMargin = true; showCore = true; showTls = true;
        document.getElementById("chkOutlineOnly").checked = false;
        document.getElementById("rngThresh").value = 28; document.getElementById("valThresh").textContent = "28%";
      }} else if (m === "ici") {{
        showMargin = true; showCore = false; showTls = true;
        document.getElementById("chkOutlineOnly").checked = true;
        document.getElementById("rngThresh").value = 48; document.getElementById("valThresh").textContent = "48%";
        cmapName = "magma";
      }} else {{
        showMargin = false; showCore = true; showTls = false;
        document.getElementById("chkOutlineOnly").checked = false;
        document.getElementById("rngThresh").value = 34; document.getElementById("valThresh").textContent = "34%";
        cmapName = "inferno";
      }}
      document.querySelectorAll(".cmap-btn").forEach(x => x.classList.toggle("active", x.dataset.cmap === cmapName));
      syncZonePills(); rebuildDynamicTextures(curIdx); render();
    }});

    document.getElementById("pillMargin").onclick = () => {{ showMargin = !showMargin; syncZonePills(); rebuildDynamicTextures(curIdx); render(); }};
    document.getElementById("pillCore").onclick = () => {{ showCore = !showCore; syncZonePills(); rebuildDynamicTextures(curIdx); render(); }};
    document.getElementById("pillTls").onclick = () => {{ showTls = !showTls; syncZonePills(); rebuildDynamicTextures(curIdx); render(); }};
    document.querySelectorAll(".cmap-btn").forEach(b => b.onclick = () => {{
      cmapName = b.dataset.cmap;
      document.querySelectorAll(".cmap-btn").forEach(x => x.classList.toggle("active", x === b));
      rebuildDynamicTextures(curIdx); render();
    }});
    for (const [rng, lbl] of [["rngDark","valDark"],["rngZone","valZone"],["rngHeat","valHeat"],["rngThresh","valThresh"]]) {{
      document.getElementById(rng).addEventListener("input", e => {{
        document.getElementById(lbl).textContent = e.target.value + "%";
        if (rng === "rngThresh") rebuildDynamicTextures(curIdx);
        render();
      }});
    }}
    for (const id of ["chkOutlineOnly", "chkContours"]) document.getElementById(id).addEventListener("change", () => {{ rebuildDynamicTextures(curIdx); render(); }});
    for (const id of ["chkHeat", "chkWindows"]) document.getElementById(id).addEventListener("change", render);

    function jumpFromMinimap(e) {{
      if (!cache[curIdx].ready) return;
      const s = SLIDES[curIdx], r = miniCanvas.getBoundingClientRect();
      const sc = Math.min(miniCanvas.width / s.hd_w, miniCanvas.height / s.hd_h);
      const dw = s.hd_w * sc, dh = s.hd_h * sc;
      const ox = (miniCanvas.width - dw) / 2, oy = (miniCanvas.height - dh) / 2;
      const nx = Math.min(1, Math.max(0, ((e.clientX - r.left) * (miniCanvas.width / r.width) - ox) / dw));
      const ny = Math.min(1, Math.max(0, ((e.clientY - r.top) * (miniCanvas.height / r.height) - oy) / dh));
      const box = viewportBox();
      const baseScale = Math.min(box.w / s.hd_w, box.h / s.hd_h) * 0.93 * zoom;
      panX = (0.5 - nx) * s.hd_w * baseScale; panY = (0.5 - ny) * s.hd_h * baseScale;
      render();
    }}
    miniCanvas.addEventListener("mousedown", e => {{ draggingMini = true; jumpFromMinimap(e); }});
    miniCanvas.addEventListener("mousemove", e => {{ if (draggingMini) jumpFromMinimap(e); }});

    canvas.addEventListener("wheel", e => {{
      e.preventDefault();
      zoom = Math.min(5.5, Math.max(0.7, zoom + (e.deltaY < 0 ? 0.28 : -0.28)));
      render();
    }}, {{ passive: false }});
    canvas.addEventListener("mousedown", e => {{
      const box = viewportBox();
      if (viewMode === "split" && Math.abs(e.clientX - (box.x + splitFrac * box.w)) < 26) {{ draggingSplit = true; return; }}
      if (rulerOn && viewMode !== "quad") {{
        const rect = slideRectInBox(box, SLIDES[curIdx]);
        const pt = [(e.clientX - rect.dx) / rect.dw, (e.clientY - rect.dy) / rect.dh];
        rulerStart = pt; rulerEnd = pt; draggingRuler = true; render(); return;
      }}
      draggingPan = true; dragSX = e.clientX - panX; dragSY = e.clientY - panY;
    }});
    window.addEventListener("mouseup", () => {{ draggingSplit = false; draggingPan = false; draggingRuler = false; draggingMini = false; }});
    canvas.addEventListener("mousemove", e => {{
      mouseX = e.clientX; mouseY = e.clientY;
      const box = viewportBox();
      updateHoverProbe(e);
      if (draggingSplit) {{ splitFrac = Math.min(0.95, Math.max(0.05, (e.clientX - box.x) / box.w)); render(); return; }}
      if (draggingRuler) {{
        const rect = slideRectInBox(box, SLIDES[curIdx]);
        rulerEnd = [(e.clientX - rect.dx) / rect.dw, (e.clientY - rect.dy) / rect.dh];
        render(); return;
      }}
      if (draggingPan) {{ panX = e.clientX - dragSX; panY = e.clientY - dragSY; render(); return; }}
      if (viewMode === "split" && Math.abs(e.clientX - (box.x + splitFrac * box.w)) < 26) canvas.style.cursor = "ew-resize";
      else if (rulerOn) canvas.style.cursor = "crosshair";
      else canvas.style.cursor = loupeOn ? "none" : "grab";
      if (loupeOn) render();
    }});
    canvas.addEventListener("mouseleave", () => {{ document.getElementById("hoverProbe").style.opacity = "0"; }});

    window.addEventListener("keydown", e => {{
      if (e.key === "1") setMode("single");
      if (e.key === "2") setMode("split");
      if (e.key === "3") setMode("quad");
      if (e.key === "l" || e.key === "L") document.getElementById("toolLoupe").click();
      if (e.key === "m" || e.key === "M") document.getElementById("toolRuler").click();
      if (e.key === "n" || e.key === "N") document.getElementById("toolMini").click();
      if (e.key === "r" || e.key === "R") document.getElementById("btnRst").click();
      if (e.key === "t" || e.key === "T") document.getElementById("btnTheme").click();
      if (e.key === "Escape") document.getElementById("reportModal").classList.add("hidden");
      if (e.key === "ArrowRight") selectSlide(curIdx + 1);
      if (e.key === "ArrowLeft") selectSlide(curIdx - 1);
    }});
    window.addEventListener("resize", render);

    // Deterministic URL Query Parameter Boot (?lang=zh&theme=light&mode=quad&tab=drugs&slide=4&report=1)
    const params = new URLSearchParams(window.location.search);
    if (params.get("lang") === "zh") lang = "zh";
    if (params.get("theme") === "light") {{
      lightTheme = true;
      document.documentElement.classList.add("light");
      document.getElementById("btnTheme").textContent = "☀️";
    }}
    if (["single", "split", "quad"].includes(params.get("mode"))) setMode(params.get("mode"));
    else setMode("split");
    if (["omics", "drugs", "layers"].includes(params.get("tab"))) setTab(params.get("tab"));
    const initSlide = Number(params.get("slide") || 0);
    applyI18n();
    selectSlide(isNaN(initSlide) ? 0 : initSlide).then(() => {{
      if (params.get("report") === "1") {{
        buildReportModal();
        document.getElementById("reportModal").classList.remove("hidden");
      }}
    }});
  </script>
</body>
</html>
"""


def build_v5_studio(out_path: Path = ROOT / STUDIO_V5_OUT) -> dict:
    payload = build_v5_payload(max_dim=640, webp_quality=86, crop_size=192)
    html = render_v5_studio_html(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return {
        "studio_v5_html": str(out_path),
        "slides_embedded": len(payload["slides"]),
        "pathways_embedded": len(payload["pathways"]),
        "bytes": len(html.encode("utf-8")),
        "size_mib": round(len(html.encode("utf-8")) / (1024**2), 3),
        "sha256": digest(out_path),
    }


def verify_v5_studio() -> None:
    out_path = ROOT / STUDIO_V5_OUT
    check(out_path.is_file(), f"Missing {out_path}")
    text = out_path.read_text(encoding="utf-8")
    check(len(text.encode("utf-8")) < 8 * 1024**2, "Studio v5 HTML exceeds 8 MiB limit")
    for token in (
        "PathStrata-Omni Clinical Studio",
        "v5.0",
        "EN / 中文",
        "16 通路虚拟多组学",
        "M01_immune_checkpoints",
        "M16_epigenetic_stemness_hippo",
        "13,336 WSIs",
        "Split Curtain",
        "Clinical Report",
    ):
        check(token in text, f"Missing expected Studio v5 token: {token}")
    print(json.dumps({
        "status": "verified",
        "studio": "PathStrata-Omni Clinical Studio v5.0",
        "sha256": digest(out_path),
        "bytes": len(text.encode("utf-8")),
    }))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("verify")
    args = p.parse_args()
    if args.cmd == "build":
        print(json.dumps(build_v5_studio(), indent=2))
    elif args.cmd == "verify":
        verify_v5_studio()


if __name__ == "__main__":
    main()
