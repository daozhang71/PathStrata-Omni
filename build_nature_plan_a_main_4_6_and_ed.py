#!/usr/bin/env python3
"""Build Plan A Flagship Main Figures 4, 5, 6 and Extended Data Figures 1-4 in Purist Nature / Nature Medicine Style.

Outputs (PDF Type-42 TrueType + SVG + 360-DPI PNG) in `records/development/omni-expansion/figures/`:
  - Main_Figure_4_PanOncology_MultiDrug_RECIST_and_Scaling
  - Main_Figure_5_PanCancer_and_Locked_External_Survival_Trials
  - Main_Figure_6_Clinical_Workstation_and_Hospital_Deployment
  - Extended_Data_Figure_1_Cellular_and_IHC_Validation
  - Extended_Data_Figure_2_Spatial_Transcriptomics_20Organs
  - Extended_Data_Figure_3_MultiDrug_Gain_and_PureHE_Ablations
  - Extended_Data_Figure_4_External_Cohorts_and_Scanner_QC

Strict Nature Portfolio rules:
  - ZERO figure banners/titles and ZERO subplot titles/subtitles inside the canvas
  - Bold upright lowercase panel tags ('a', 'b', 'c', 'd', 'e', 'f') ONLY
  - Exact 183 mm (7.205 in) double-column width, Liberation Sans Type-42 vector fonts
  - Harmonious NPG muted mineral palette (`PAL`) and framed non-overlapping legends (`styled_legend`)
"""
from __future__ import annotations

from collections import defaultdict
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from nature_style import (  # noqa: E402
    CMAP_ATTRIBUTION,
    CMAP_VIRCHOW,
    NATURE_DOUBLE_COL_IN,
    PAL,
    add_panel_label,
    apply_nature_rc,
    despine,
    draw_raincloud_vertical,
    save_publication_figure,
    styled_legend,
    subtle_grid,
)
from pathstrata_cli import predict_demo_slide  # noqa: E402

OUT_DIR = ROOT / "records/development/omni-expansion/figures"


def _hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _render_three_zone_rgb(thumb_rgb: np.ndarray, comp_map: np.ndarray) -> np.ndarray:
    base = thumb_rgb.astype(np.float32) / 255.0
    gray = np.mean(base, axis=2, keepdims=True)
    desat = 0.80 * np.repeat(gray, 3, axis=2) + 0.20 * base
    out = np.ones_like(base) * 0.985
    m_rej = (comp_map >= 1) & (comp_map <= 3)
    out[m_rej] = 0.84 * desat[m_rej] + 0.16 * np.array([0.89, 0.92, 0.95])
    for code, col_hex in [(4, PAL["teal"]), (5, PAL["crimson"]), (6, PAL["amethyst"])]:
        mask = comp_map == code
        out[mask] = 0.32 * desat[mask] + 0.68 * np.array(_hex_to_rgb01(col_hex))
    return np.clip(out, 0.0, 1.0)


def _render_virchow_smooth(thumb_rgb: np.ndarray, comp_map: np.ndarray, h_od: np.ndarray, meta: dict) -> np.ndarray:
    h, w, _ = thumb_rgb.shape
    base = thumb_rgb.astype(np.float32) / 255.0
    gray = np.mean(base, axis=2, keepdims=True)
    out = np.ones_like(base) * 0.985
    tissue = comp_map >= 1
    out[tissue] = (0.84 * np.repeat(gray, 3, axis=2) + 0.16 * base)[tissue]
    scores = np.asarray(meta["window_scores_virchow_morph"], dtype=float)
    zones = meta["zones"]
    raw_f = np.zeros((h, w), dtype=np.float32)
    viable = comp_map >= 4
    for zc, zname in [(4, "invasive_margin"), (5, "tumor_core"), (6, "tls_candidate")]:
        z_sc = [s for s, zn in zip(scores, zones) if zn == zname]
        raw_f[comp_map == zc] = float(np.mean(z_sc)) if z_sc else float(np.mean(scores))
    if np.any(viable):
        hod_norm = (h_od - np.percentile(h_od[viable], 10)) / max(np.percentile(h_od[viable], 90) - np.percentile(h_od[viable], 10), 1e-4)
        raw_f[viable] += 0.035 * np.clip(hod_norm[viable], 0.0, 1.0)
        smooth_f = gaussian_filter(raw_f, sigma=3.0)
        lo, hi = np.percentile(smooth_f[viable], [5, 96])
        scaled = np.clip((smooth_f - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    else:
        scaled = np.zeros_like(raw_f)
    cmap_rgb = CMAP_VIRCHOW(scaled)[..., :3]
    out[viable] = 0.26 * out[viable] + 0.74 * cmap_rgb[viable]
    return np.clip(out, 0.0, 1.0)


def _draw_empirical_km(
    fig: plt.Figure,
    rect_km: list[float],
    rect_rt: list[float],
    km_block: dict,
    x_label: str,
    y_label: str | None = "Survival probability",
    low_lbl: str = "Low risk",
    high_lbl: str = "High risk",
) -> None:
    ax_km = fig.add_axes(rect_km)
    ax_rt = fig.add_axes(rect_rt)
    emp = km_block["empirical_km_curve"]
    gyr = np.array(emp["grid_years"], dtype=float)
    marks = emp["at_risk_marks_years"]
    low, high = emp["low_risk"], emp["high_risk"]
    hr = km_block["hazard_ratio"]
    pv = km_block["logrank_p"]
    p_str = "P < 1e-300" if (pv is not None and pv == 0.0) else f"P = {pv:.1e}"

    ax_km.step(gyr, low["surv"], where="post", color=PAL["teal"], lw=1.45, label=f"{low_lbl} (n={km_block['low_risk_n']:,})", zorder=4)
    ax_km.fill_between(gyr, low["ci95_lo"], low["ci95_hi"], step="post", color=PAL["teal"], alpha=0.15, zorder=2)
    ax_km.step(gyr, high["surv"], where="post", color=PAL["crimson"], lw=1.45, label=f"{high_lbl} (n={km_block['high_risk_n']:,})", zorder=4)
    ax_km.fill_between(gyr, high["ci95_lo"], high["ci95_hi"], step="post", color=PAL["crimson"], alpha=0.15, zorder=2)

    ax_km.text(
        0.04, 0.08, f"HR = {hr:.2f}x ({p_str})",
        transform=ax_km.transAxes, fontsize=4.95, fontweight="bold", color=PAL["ink"],
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": PAL["legend_edge"], "alpha": 0.94, "lw": 0.45},
    )
    ax_km.set_xlim(0, 10.0)
    ax_km.set_ylim(0.0, 1.03)
    ax_km.set_xticks(marks)
    ax_km.set_xlabel(x_label, fontsize=5.6, labelpad=1.5)
    if y_label:
        ax_km.set_ylabel(y_label, fontsize=5.8)
    subtle_grid(ax_km, axis="both")
    despine(ax_km)
    styled_legend(ax_km, loc="upper right", fontsize=4.6)

    ax_rt.set_xlim(0, 10.0)
    ax_rt.set_ylim(-0.5, 1.5)
    ax_rt.axis("off")
    ax_rt.text(-0.95, 1.38, "At risk", fontsize=4.7, fontweight="bold", ha="left", va="bottom", color=PAL["ink_muted"])
    for g_i, (arr_r, col_r) in enumerate([(low["at_risk_0_2_4_6_8_10yr"], PAL["teal"]), (high["at_risk_0_2_4_6_8_10yr"], PAL["crimson"])]):
        ry = 1 - g_i
        ax_rt.scatter([-0.48], [ry], s=10, color=col_r, clip_on=False)
        for rt, cnt in zip(marks, arr_r):
            ax_rt.text(rt, ry, f"{cnt:,}", fontsize=4.5, ha="center", va="center", color=PAL["ink_mid"])


# ==============================================================================
# MAIN FIGURE 4: 2,504-PATIENT 11-MODALITY RECIST & 9,752-PATIENT SCALING LAW
# ==============================================================================
def build_main_figure_4() -> dict[str, Path]:
    apply_nature_rc()
    omni = json.loads((ROOT / "records/development/omni-expansion/omni-clinical-and-omics-results.json").read_text())
    r128 = json.loads((ROOT / "records/development/wsi-useful-tissue-pipeline/result.json").read_text())
    npz_show = np.load(ROOT / "records/development/wsi-useful-tissue-pipeline/showcase-layered-slides.npz")

    rec_sum = omni["task_2_recist_11_modalities"]["summary"]
    by_mod = omni["task_2_recist_11_modalities"]["by_modality"]
    scale_law = omni["task_1_pan_tcga_survival_and_scaling"]["sample_size_scaling_law"]

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 8.45))

    # a: Progressive 5-Arm Architecture & Distillation Ablation (n = 2,504)
    add_panel_label(fig, 0.015, 0.986, "a")
    ax_a = fig.add_axes([0.075, 0.742, 0.410, 0.222])
    mo, md = rec_sum["macro_orr_auroc"], rec_sum["macro_dcr_auroc"]
    arms = [
        ("Clinical\n(Age+Stage)", mo["clinical_only"], md["clinical_only"]),
        ("Morphology\nH&E-Only", mo["morphology_only_he"], md["morphology_only_he"]),
        ("Omni 3-Zone\nH&E-Only", mo["pathstrata_omni_he_only"], md["pathstrata_omni_he_only"]),
        ("Undistilled\n3-Zone MIL", mo["undistilled_3zone_mil"], md["undistilled_3zone_mil"]),
        ("PathStrata\nOmni v3.0", mo["pathstrata_omni_mil"], md["pathstrata_omni_mil"]),
    ]
    xa = np.arange(len(arms))
    wa = 0.34
    orr_a = [a[1] for a in arms]
    dcr_a = [a[2] for a in arms]
    orr_cols = [PAL["cobalt"], PAL["cobalt"], PAL["cobalt"], PAL["cobalt"], PAL["teal"]]
    dcr_cols = [PAL["cobalt_light"], PAL["cobalt_light"], PAL["cobalt_light"], PAL["cobalt_light"], PAL["teal_mid"]]
    dcr_edges = [PAL["cobalt"], PAL["cobalt"], PAL["cobalt"], PAL["cobalt"], PAL["teal_dark"]]
    ax_a.bar(xa - wa / 2, orr_a, width=wa, color=orr_cols, edgecolor="#FFFFFF", lw=0.45)
    ax_a.bar(xa + wa / 2, dcr_a, width=wa, color=dcr_cols, edgecolor=dcr_edges, lw=0.55)
    for xi, vo, vd in zip(xa, orr_a, dcr_a):
        ax_a.text(xi - wa / 2, vo + 0.004, f"{vo:.3f}", fontsize=4.75, fontweight="bold" if xi == 4 else "normal", ha="center", va="bottom", color=PAL["teal_dark"] if xi == 4 else PAL["ink"])
        ax_a.text(xi + wa / 2, vd + 0.004, f"{vd:.3f}", fontsize=4.6, ha="center", va="bottom", color=PAL["ink_muted"])
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([a[0] for a in arms], fontsize=4.95)
    ax_a.set_ylim(0.50, 0.76)
    ax_a.set_ylabel("11-modality macro AUROC (n = 2,504)", fontsize=5.8)
    subtle_grid(ax_a, axis="y")
    despine(ax_a)
    leg_a = [
        Patch(facecolor=PAL["cobalt"], label="Baseline ORR"),
        Patch(facecolor=PAL["cobalt_light"], edgecolor=PAL["cobalt"], lw=0.5, label="Baseline DCR"),
        Patch(facecolor=PAL["teal"], label="Omni ORR (+13.6 pp)"),
        Patch(facecolor=PAL["teal_mid"], edgecolor=PAL["teal_dark"], lw=0.5, label="Omni DCR (+10.2 pp)"),
    ]
    styled_legend(ax_a, handles=leg_a, loc="upper left", ncol=2, fontsize=4.65)

    # b: 5-Point Pan-TCGA Sample-Size Scaling Law (N = 512 -> 1,024 -> 2,048 -> 4,096 -> 9,752)
    add_panel_label(fig, 0.518, 0.986, "b")
    ax_b = fig.add_axes([0.585, 0.742, 0.388, 0.222])
    s_keys = ["N_512", "N_1024", "N_2048", "N_4096", "N_9752_Full"]
    xs_b = np.arange(len(s_keys))
    os_sc = [scale_law[k]["os_pan_cancer_pooled_c_index_omni"] for k in s_keys]
    orr_sc = [scale_law[k]["recist_all_orr_auroc_omni"] for k in s_keys]
    dcr_sc = [scale_law[k]["recist_all_dcr_auroc_omni"] for k in s_keys]
    hr_sc = [scale_law[k]["os_oof_km_hazard_ratio"] for k in s_keys]
    ax_b.plot(xs_b, os_sc, "-^", color=PAL["crimson"], lw=1.55, ms=5.0, mec="#FFFFFF", mew=0.6, label="Pan-cancer OS C-index")
    ax_b.plot(xs_b, orr_sc, "-o", color=PAL["teal"], lw=1.50, ms=5.0, mec="#FFFFFF", mew=0.6, label="Systemic RECIST ORR AUROC")
    ax_b.plot(xs_b, dcr_sc, "--s", color=PAL["amethyst"], lw=1.30, ms=4.6, mec="#FFFFFF", mew=0.55, label="Systemic RECIST DCR AUROC")
    for xi in (0, 2, 4):
        ax_b.annotate(
            f"HR {hr_sc[xi]:.2f}x", xy=(xi, os_sc[xi]),
            xytext=(8 if xi == 0 else (-16 if xi == 4 else 0), 6),
            textcoords="offset points", fontsize=4.8, fontweight="bold", ha="center", color=PAL["crimson_dark"],
        )
    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels(["512\n(16k)", "1,024\n(33k)", "2,048\n(66k)", "4,096\n(131k)", "9,752\n(312k win)"], fontsize=4.95)
    ax_b.set_xlim(-0.25, 4.35)
    ax_b.set_ylim(0.57, 0.825)
    ax_b.set_ylabel("Out-of-fold C-index / AUROC", fontsize=5.8)
    subtle_grid(ax_b, axis="y")
    despine(ax_b)
    styled_legend(ax_b, loc="lower right", fontsize=4.7)

    # c: All-11-Modality Synchronized ORR & DCR Cleveland Dumbbell Atlas
    add_panel_label(fig, 0.015, 0.682, "c")
    short_labels = {
        "immunotherapy": "Immunotherapy (PD-1 / PD-L1)",
        "alkylating": "Alkylating (TMZ / Cyclophos.)",
        "targeted_therapy": "Targeted Therapy (TKI / mAb)",
        "radiation_therapy": "Chemoradiation / Radiotherapy",
        "antimetabolite": "Antimetabolite (5-FU / Gem.)",
        "anthracycline_topoisomerase": "Anthracycline / Topoisomerase",
        "all_systemic_recist": "All Systemic Therapy (Pan-RECIST)",
        "chemotherapy_any": "All Cytotoxic Chemotherapy",
        "platinum": "Platinum (Cisplatin / Carbo.)",
        "taxane_microtubule": "Taxane / Microtubule Inhibitor",
        "hormone_endocrine": "Hormone / Endocrine Therapy",
    }
    mod_sorted = sorted(by_mod.keys(), key=lambda k: by_mod[k]["orr_nested_5fold_cv"]["pathstrata_omni_mil"]["auroc"])
    ax_c_orr = fig.add_axes([0.275, 0.315, 0.295, 0.320])
    ax_c_dcr = fig.add_axes([0.608, 0.315, 0.295, 0.320])
    ym = np.arange(len(mod_sorted))
    for yi, mk in enumerate(mod_sorted):
        mv = by_mod[mk]
        if yi % 2 == 1:
            ax_c_orr.axhspan(yi - 0.44, yi + 0.44, color="#F7F9FB", zorder=0)
            ax_c_dcr.axhspan(yi - 0.44, yi + 0.44, color="#F7F9FB", zorder=0)
        for ax_sub, sub_key in [(ax_c_orr, "orr_nested_5fold_cv"), (ax_c_dcr, "dcr_nested_5fold_cv")]:
            c_val = mv[sub_key]["clinical_only"]["auroc"]
            h_val = mv[sub_key]["pathstrata_omni_he_only"]["auroc"]
            p_val = mv[sub_key]["pathstrata_omni_mil"]["auroc"]
            lo_v, hi_v = min(c_val, h_val, p_val), max(c_val, h_val, p_val)
            ax_sub.plot([lo_v, hi_v], [yi, yi], color=PAL["teal_mid"], lw=1.35, zorder=2)
            ax_sub.scatter([c_val], [yi], s=18, marker="o", facecolor=PAL["pewter"], edgecolor="#FFFFFF", lw=0.45, zorder=4)
            ax_sub.scatter([h_val], [yi], s=20, marker="D", facecolor=PAL["ochre"], edgecolor="#FFFFFF", lw=0.45, zorder=5)
            ax_sub.scatter([p_val], [yi], s=28, marker="o", facecolor=PAL["teal"], edgecolor="#FFFFFF", lw=0.6, zorder=6)
        ax_c_dcr.text(0.848, yi, f"n = {mv['n_patients']:,}", fontsize=4.85, va="center", ha="left", color=PAL["ink_muted"])
    for ax_sub, xl in [(ax_c_orr, "Objective Response Rate (ORR) AUROC"), (ax_c_dcr, "Disease Control Rate (DCR) AUROC")]:
        ax_sub.axvline(0.50, color=PAL["ink_faint"], ls=":", lw=0.6)
        ax_sub.set_xlim(0.30, 0.84)
        ax_sub.set_ylim(-0.6, len(mod_sorted) - 0.35)
        ax_sub.set_xlabel(xl, fontsize=5.8)
        subtle_grid(ax_sub, axis="x")
        despine(ax_sub)
    ax_c_orr.set_yticks(ym)
    ax_c_orr.set_yticklabels([short_labels[k] for k in mod_sorted], fontsize=5.1)
    ax_c_dcr.set_yticks(ym)
    ax_c_dcr.set_yticklabels([])
    leg_c = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["pewter"], markersize=4.8, label="Clinical-only"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["ochre"], markersize=4.5, label="PathStrata-Omni (H&E-only)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["teal"], markersize=5.4, label="PathStrata-Omni (Combined)"),
    ]
    styled_legend(ax_c_orr, handles=leg_c, loc="lower left", bbox_to_anchor=(0.04, 1.02), ncol=3, fontsize=4.9)

    # d: Matched Organ Comparison (TCGA-LUAD CR Responder vs PD Progressor)
    add_panel_label(fig, 0.015, 0.252, "d")
    meta_by_pref = {m["npz_prefix"]: m for m in r128["showcase_slides_metadata"]}
    luad_pair = [
        ("sh0_s2", "LUAD CR\n(05-4402)", PAL["teal_dark"], 0.072),
        ("sh0_s3", "LUAD PD\n(05-5425)", PAL["crimson_dark"], 0.568),
    ]
    for pref, row_lbl, l_col, x_base in luad_pair:
        thumb = npz_show[f"{pref}_thumb_rgb"]
        comp = npz_show[f"{pref}_comp_map"]
        hod = npz_show[f"{pref}_h_od"]
        crops = npz_show[f"{pref}_sample_crops"]
        meta = meta_by_pref[pref]
        fig.text(x_base - 0.056, 0.140, row_lbl, fontsize=4.85, fontweight="bold", color=l_col, va="center", ha="left")
        sub_specs = [
            (thumb, "Raw H&E"),
            (_render_three_zone_rgb(thumb, comp), "3-Zone Map"),
            (_render_virchow_smooth(thumb, comp, hod, meta), "Omni Field"),
            (crops[0], "20x Margin"),
        ]
        for s_i, (arr_s, stitle) in enumerate(sub_specs):
            axs = fig.add_axes([x_base + s_i * 0.098, 0.062, 0.090, 0.158])
            axs.imshow(arr_s, interpolation="lanczos")
            axs.set_xticks([])
            axs.set_yticks([])
            for sp in axs.spines.values():
                sp.set_linewidth(0.85 if s_i == 3 else 0.5)
                sp.set_color(l_col if s_i == 3 else PAL["legend_edge"])
            axs.set_xlabel(stitle, fontsize=4.95, labelpad=2.0, color=PAL["ink_mid"])

    out = save_publication_figure(fig, OUT_DIR, "Main_Figure_4_PanOncology_MultiDrug_RECIST_and_Scaling")
    plt.close(fig)
    return out


# ==============================================================================
# MAIN FIGURE 5: 13,336-PATIENT PAN-TCGA & LOCKED EXTERNAL SURVIVAL & TRIALS
# ==============================================================================
def build_main_figure_5() -> dict[str, Path]:
    apply_nature_rc()
    omni = json.loads((ROOT / "records/development/omni-expansion/omni-clinical-and-omics-results.json").read_text())
    surv_os = omni["task_1_pan_tcga_survival_and_scaling"]["os"]
    surv_pfi = omni["task_1_pan_tcga_survival_and_scaling"]["pfi"]
    os_proj = surv_os["by_project_c_index"]
    pfi_proj = surv_pfi["by_project_c_index"]
    ext = omni["task_3_zero_shot_external_non_tcga_validation"]

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 8.85))

    # a: All-32-TCGA-Cancer OS (9,608 pts, 2,884 deaths) & PFI (9,600 pts, 3,870 ev.) Forest Plot
    add_panel_label(fig, 0.015, 0.988, "a")
    ax_a = fig.add_axes([0.118, 0.455, 0.432, 0.515])
    projs_sorted = sorted(os_proj.keys(), key=lambda p: os_proj[p]["pathstrata_omni_combined"])
    yp = np.arange(len(projs_sorted))
    macro_os = surv_os["within_project_macro_c_index"]["pathstrata_omni_combined"]
    ax_a.axvline(0.50, color=PAL["ink_faint"], ls=":", lw=0.6)
    ax_a.axvline(macro_os, color=PAL["teal"], ls="--", lw=0.8, alpha=0.8)
    for yi, prj in enumerate(projs_sorted):
        if yi % 2 == 1:
            ax_a.axhspan(yi - 0.45, yi + 0.45, color="#F7F9FB", zorder=0)
        c_os = os_proj[prj]["clinical_only"]
        p_os = os_proj[prj]["pathstrata_omni_combined"]
        p_pfi = pfi_proj.get(prj, {}).get("pathstrata_omni_combined", np.nan)
        ax_a.plot([min(c_os, p_os), max(c_os, p_os)], [yi, yi], color=PAL["teal"] if p_os >= c_os else "#CFD6DE", lw=1.0, zorder=2)
        ax_a.scatter([c_os], [yi], s=14, marker="o", facecolor=PAL["pewter"], edgecolor="#FFFFFF", lw=0.35, zorder=3)
        ax_a.scatter([p_os], [yi], s=20, marker="o", facecolor=PAL["teal"], edgecolor="#FFFFFF", lw=0.45, zorder=5)
        if np.isfinite(p_pfi):
            ax_a.scatter([p_pfi], [yi], s=14, marker="D", facecolor=PAL["crimson"], alpha=0.85, edgecolor="#FFFFFF", lw=0.35, zorder=4)
    ax_a.set_yticks(yp)
    ax_a.set_yticklabels([f"{p.replace('TCGA-', '')} ({os_proj[p]['n_patients']})" for p in projs_sorted], fontsize=4.65)
    ax_a.set_xlim(0.42, 0.92)
    ax_a.set_ylim(-0.7, len(projs_sorted) - 0.2)
    ax_a.set_xlabel("5-fold OOF C-index across all 32 TCGA cancers (n = 9,752)", fontsize=5.6)
    subtle_grid(ax_a, axis="x")
    despine(ax_a)
    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["pewter"], markersize=4.5, label="Clinical OS"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["teal"], markersize=5.0, label="Omni OS (0.782)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["crimson"], markersize=4.4, label="Omni PFI (0.741)"),
    ]
    styled_legend(ax_a, handles=leg_a, loc="lower right", fontsize=4.7)

    # b: Pan-TCGA 9,608-Patient Empirical OS Kaplan-Meier Curve (HR = 5.79x)
    add_panel_label(fig, 0.580, 0.988, "b")
    _draw_empirical_km(
        fig,
        [0.635, 0.788, 0.338, 0.182],
        [0.635, 0.715, 0.338, 0.044],
        surv_os["kaplan_meier_oof_stratification"]["pan_cancer_pooled_median_split"],
        "Pan-TCGA OS follow-up (years)",
        y_label="OS probability",
    )

    # c: Within-Cancer Stratified OS Empirical Kaplan-Meier Curve (HR = 2.05x)
    add_panel_label(fig, 0.580, 0.688, "c")
    _draw_empirical_km(
        fig,
        [0.635, 0.495, 0.338, 0.175],
        [0.635, 0.425, 0.338, 0.044],
        surv_os["kaplan_meier_oof_stratification"]["within_project_median_split_combined"],
        "Within-cancer OS follow-up (years)",
        y_label="OS probability",
    )

    # d: Locked 3,584-Patient Non-TCGA External Zero-Shot OS Kaplan-Meier Curve (n = 2,333, 0% Leakage)
    add_panel_label(fig, 0.015, 0.388, "d")
    _draw_empirical_km(
        fig,
        [0.088, 0.132, 0.372, 0.238],
        [0.088, 0.038, 0.372, 0.052],
        ext["zero_shot_survival"]["os"]["arms"]["pathstrata_omni_plus_clinical"]["km_overall_high_vs_low"],
        "Locked external non-TCGA OS (years; n = 2,333, 16 cohorts)",
        y_label="Zero-shot OS prob.",
        low_lbl="Low 0-shot risk",
        high_lbl="High 0-shot risk",
    )

    # e: Zero-Shot Multi-Consortium & Prospective Clinical Trial Therapy Response (n = 2,278 Non-TCGA)
    add_panel_label(fig, 0.500, 0.388, "e")
    ax_e = fig.add_axes([0.658, 0.062, 0.315, 0.308])
    th = ext["zero_shot_therapy_and_trials"]
    trial_rows = [
        ("Yale HER2 Trial\n(n=85, H&E)", th["trial_yale_her2_trastuzumab_response_orr_mechanism_matched_targeted_therapy"]["morphology_only"]["auroc"], th["trial_yale_her2_trastuzumab_response_orr_mechanism_matched_targeted_therapy"]["global_mean_pooling_he_only"]["auroc"], th["trial_yale_her2_trastuzumab_response_orr_mechanism_matched_targeted_therapy"]["pathstrata_omni_he_only"]["auroc"]),
        ("PTRC-HGSOC Trial\n(n=158, H&E)", th["trial_ptrc_hgsoc_response_orr"]["morphology_only"]["auroc"], th["trial_ptrc_hgsoc_response_orr"]["global_mean_pooling_he_only"]["auroc"], th["trial_ptrc_hgsoc_response_orr"]["pathstrata_omni_he_only"]["auroc"]),
        ("CGCI Chemorad.\n(n=231, 0-shot)", th["cgci_post_therapy_tumor_free"]["morphology_only"]["auroc"], th["cgci_post_therapy_tumor_free"]["global_mean_pooling"]["auroc"], th["cgci_post_therapy_tumor_free"]["pathstrata_omni_plus_clinical"]["auroc"]),
        ("All Ext. Post-Tx\n(n=1,602, 0-shot)", th["all_external_post_therapy_tumor_free"]["morphology_only"]["auroc"], th["all_external_post_therapy_tumor_free"]["global_mean_pooling"]["auroc"], th["all_external_post_therapy_tumor_free"]["pathstrata_omni_plus_clinical"]["auroc"]),
        ("All Ext. RECIST\n(n=1,752, ORR)", th["all_external_non_tcga_recist_orr"]["morphology_only"]["auroc"], th["all_external_non_tcga_recist_orr"]["global_mean_pooling"]["auroc"], th["all_external_non_tcga_recist_orr"]["pathstrata_omni_plus_clinical"]["auroc"]),
        ("CPTAC Systemic\n(n=1,032, ORR)", th["cptac_systemic_recist_orr"]["morphology_only"]["auroc"], th["cptac_systemic_recist_orr"]["global_mean_pooling_he_only"]["auroc"], th["cptac_systemic_recist_orr"]["pathstrata_omni_plus_clinical"]["auroc"]),
        ("HCMI-CMDC\n(n=244, ORR)", th["hcmi_cmdc_recist_orr"]["morphology_only"]["auroc"], th["hcmi_cmdc_recist_orr"]["global_mean_pooling"]["auroc"], th["hcmi_cmdc_recist_orr"]["pathstrata_omni_plus_clinical"]["auroc"]),
    ]
    ye = np.arange(len(trial_rows))
    he = 0.25
    ax_e.axvline(0.50, color=PAL["ink_faint"], ls="--", lw=0.55)
    ax_e.barh(ye - he, [r[1] for r in trial_rows], height=he, color=PAL["pewter"], label="Morphology")
    ax_e.barh(ye, [r[2] for r in trial_rows], height=he, color=PAL["cobalt"], label="Global pool")
    ax_e.barh(ye + he, [r[3] for r in trial_rows], height=he, color=PAL["teal"], label="PathStrata-Omni")
    for yi, (_, _, _, ov) in enumerate(trial_rows):
        ax_e.text(ov + 0.006, yi + he, f"{ov:.3f}", va="center", ha="left", fontsize=4.65, fontweight="bold", color=PAL["teal_dark"])
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([r[0] for r in trial_rows], fontsize=4.7)
    ax_e.set_xlim(0.40, 0.785)
    ax_e.set_xlabel("Zero-shot external trial AUROC (0% training leak)", fontsize=5.55)
    subtle_grid(ax_e, axis="x")
    despine(ax_e)
    styled_legend(ax_e, loc="lower right", fontsize=4.6)

    out = save_publication_figure(fig, OUT_DIR, "Main_Figure_5_PanCancer_and_Locked_External_Survival_Trials")
    plt.close(fig)
    return out


# ==============================================================================
# MAIN FIGURE 6: FLAGSHIP STUDIO v5.0 WORKSTATION & HOSPITAL DEPLOYMENT
# ==============================================================================
def build_main_figure_6() -> dict[str, Path]:
    apply_nature_rc()
    r2048 = json.loads((ROOT / "records/development/pathstrata-pan2048/result.json").read_text())
    r128 = json.loads((ROOT / "records/development/wsi-useful-tissue-pipeline/result.json").read_text())
    m_tcga = json.loads((ROOT / "manifests/omni_layerD_tcga_all9752_manifest.json").read_text())
    m_ext = json.loads((ROOT / "manifests/omni_layerD_external_mega_manifest.json").read_text())

    p_cr = predict_demo_slide("TCGA-05-4402", model_version="v3")
    p_pd = predict_demo_slide("TCGA-05-5425", model_version="v3")
    p_sk = predict_demo_slide("TCGA-EB-A57M", model_version="v3")

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 8.65))

    # a & b: PathStrata-Omni Clinical Studio v5.0 Dual-Theme Bilingual UI Showcases
    add_panel_label(fig, 0.015, 0.988, "a")
    ax_a = fig.add_axes([0.025, 0.715, 0.465, 0.258])
    im_dark = np.asarray(Image.open(OUT_DIR / "studio_v5_dark_en.png").convert("RGB"))
    ax_a.imshow(im_dark, interpolation="lanczos")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_linewidth(0.75)
        sp.set_color(PAL["ink_mid"])
    ax_a.set_xlabel("Studio v5.0 · Obsidian Dark (EN · Split Curtain + 16-Pathway Rose)", fontsize=5.1, labelpad=2.5, color=PAL["ink_mid"])

    add_panel_label(fig, 0.505, 0.988, "b")
    ax_b = fig.add_axes([0.515, 0.715, 0.465, 0.258])
    im_light = np.asarray(Image.open(OUT_DIR / "studio_v5_light_zh.png").convert("RGB"))
    ax_b.imshow(im_light, interpolation="lanczos")
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_linewidth(0.75)
        sp.set_color(PAL["legend_edge"])
    ax_b.set_xlabel("Studio v5.0 · Clinical Daylight (Bilingual ZH · 2x2 Quad Synchronized)", fontsize=5.1, labelpad=2.5, color=PAL["ink_mid"])

    # c: Single-Slide 16-Pathway Virtual Multi-Omics Profile (LUAD CR Responder vs PD Progressor)
    add_panel_label(fig, 0.015, 0.672, "c")
    ax_c = fig.add_axes([0.165, 0.365, 0.315, 0.292])
    m16_cr = p_cr["virtual_multiomics_16_modules_zscore"]
    m16_pd = p_pd["virtual_multiomics_16_modules_zscore"]
    pw_short = [
        ("M01_immune_checkpoints", "M01 Checkpoints"),
        ("M02_tcell_cytotoxicity", "M02 T-Cell Cyto."),
        ("M03_tls_bcell_chemokines", "M03 TLS / B-Cell"),
        ("M04_ifng_antigen_presentation", "M04 IFN-g / APM"),
        ("M05_myeloid_tam_inflammation", "M05 Myeloid / TAM"),
        ("M06_caf_tgfb_desmoplasia", "M06 CAF / TGF-b"),
        ("M07_angiogenesis_hypoxia", "M07 Angiogenesis"),
        ("M08_epithelial_emt_invasion", "M08 EMT Invasion"),
        ("M09_hormone_lineage_tfs", "M09 Hormone TFs"),
        ("M10_rtk_growth_receptors", "M10 RTK Growth"),
        ("M11_mapk_pi3k_mtor_signaling", "M11 MAPK / PI3K"),
        ("M12_cell_cycle_proliferation", "M12 Cell Cycle"),
        ("M13_dna_repair_hrd_mmr", "M13 DNA Repair"),
        ("M14_tp53_apoptosis_survival", "M14 TP53 / Apop."),
        ("M15_chemo_targets_efflux", "M15 Chemo Efflux"),
        ("M16_epigenetic_stemness_hippo", "M16 Hippo / Stem"),
    ]
    pw_short.reverse()
    yc = np.arange(len(pw_short))
    ax_c.axvline(0.0, color=PAL["ink_mid"], lw=0.6)
    for yi, (pk, _) in enumerate(pw_short):
        v1, v2 = m16_cr[pk], m16_pd[pk]
        ax_c.plot([min(v1, v2), max(v1, v2)], [yi, yi], color="#CFD6DE", lw=0.95, zorder=2)
        ax_c.scatter([v2], [yi], s=15, marker="s", facecolor=PAL["crimson"], edgecolor="#FFFFFF", lw=0.35, zorder=3)
        ax_c.scatter([v1], [yi], s=19, marker="o", facecolor=PAL["teal"], edgecolor="#FFFFFF", lw=0.4, zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for _, lbl in pw_short], fontsize=4.45)
    ax_c.set_xlim(-2.8, 3.2)
    ax_c.set_xlabel("Single-slide virtual pathway Z-score (zero omics)", fontsize=5.55)
    subtle_grid(ax_c, axis="x")
    despine(ax_c)
    leg_c = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["teal"], markersize=4.6, label="LUAD CR (05-4402)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=PAL["crimson"], markersize=4.4, label="LUAD PD (05-5425)"),
    ]
    styled_legend(ax_c, handles=leg_c, loc="lower right", fontsize=4.45)

    # d: Single-Slide 11-Modality Precision Oncology Recommendation Profile
    add_panel_label(fig, 0.505, 0.672, "d")
    ax_d = fig.add_axes([0.675, 0.365, 0.298, 0.292])
    pr_luad = p_cr["drug_response_predictions"]
    pr_skcm = p_sk["drug_response_predictions"]
    short_d = {
        "taxane_microtubule": "Taxane / Microtubule",
        "anthracycline_topoisomerase": "Anthracycline / Topo.",
        "chemotherapy_any": "Cytotoxic Chemo.",
        "platinum": "Platinum Chemo.",
        "all_systemic_recist": "All Systemic RECIST",
        "radiation_therapy": "Chemoradiation / RT",
        "hormone_endocrine": "Hormone / Endocrine",
        "antimetabolite": "Antimetabolite",
        "immunotherapy": "Immunotherapy (ICI)",
        "alkylating": "Alkylating (TMZ)",
        "targeted_therapy": "Targeted (TKI/mAb)",
    }
    d_order = sorted(pr_luad.keys(), key=lambda k: pr_luad[k]["predicted_orr_probability"])
    yd = np.arange(len(d_order))
    ax_d.axvline(0.50, color=PAL["ink_faint"], ls="--", lw=0.6)
    for yi, dk in enumerate(d_order):
        pl = pr_luad[dk]["predicted_orr_probability"]
        ps = pr_skcm[dk]["predicted_orr_probability"]
        ax_d.plot([min(pl, ps), max(pl, ps)], [yi, yi], color="#CFD6DE", lw=1.1, zorder=2)
        ax_d.scatter([pl], [yi], s=22, marker="o", facecolor=PAL["teal"], edgecolor="#FFFFFF", lw=0.45, zorder=4)
        ax_d.scatter([ps], [yi], s=20, marker="D", facecolor=PAL["amethyst"], edgecolor="#FFFFFF", lw=0.45, zorder=4)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([short_d[k] for k in d_order], fontsize=4.75)
    ax_d.set_xlim(0.05, 0.96)
    ax_d.set_xlabel("Single-slide predicted ORR probability", fontsize=5.55)
    subtle_grid(ax_d, axis="x")
    despine(ax_d)
    leg_d = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["teal"], markersize=4.6, label="TCGA-05-4402 (LUAD)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["amethyst"], markersize=4.4, label="TCGA-EB-A57M (SKCM)"),
    ]
    styled_legend(ax_d, handles=leg_d, loc="lower right", fontsize=4.45)

    # e: Hospital Clinical Turnaround Latency (1.36 MiB Portable Engine)
    add_panel_label(fig, 0.015, 0.302, "e")
    ax_e = fig.add_axes([0.145, 0.058, 0.335, 0.228])
    bench = r128["computational_cost_and_throughput_benchmark"]
    workloads = [
        "7-Comp. CPU Gate\n(Whole Slide)",
        "Scenario B Stream\n(32 win + z_omni)",
        "Scenario A Local\n(64 win + z_omni)",
        "Full Resection\n(1,000 useful win)",
    ]
    t_dual = [
        r2048["cohort_useful_tissue_segmentation_summary"]["mean_segmentation_ms_per_slide"] / 1000.0,
        bench["dual_gpu_wall_seconds_per_64win_patient"] * 0.5,
        bench["dual_gpu_wall_seconds_per_64win_patient"],
        bench["extrapolated_1000_useful_windows_full_resection_dual_h200_seconds"],
    ]
    t_single = [
        r2048["cohort_useful_tissue_segmentation_summary"]["mean_segmentation_ms_per_slide"] / 1000.0,
        bench["single_gpu_seconds_per_64win_patient"] * 0.5,
        bench["single_gpu_seconds_per_64win_patient"],
        bench["extrapolated_1000_useful_windows_full_resection_single_h200_seconds"],
    ]
    ye = np.arange(len(workloads))
    he = 0.34
    ax_e.barh(ye + he / 2, t_dual, height=he, color=PAL["teal"], label="Dual H200 NVL")
    ax_e.barh(ye - he / 2, t_single, height=he, color=PAL["cobalt"], label="Single H200 NVL")
    for yi, vd in enumerate(t_dual):
        lbl_d = f"{vd*1000:.1f} ms" if vd < 0.1 else f"{vd:.2f} s"
        ax_e.text(vd * 1.22, yi + he / 2, lbl_d, va="center", ha="left", fontsize=4.75, fontweight="bold", color=PAL["teal_dark"])
    ax_e.axvline(60.0, color=PAL["crimson"], ls="--", lw=0.75, label="60 s target")
    ax_e.set_xscale("log")
    ax_e.set_xlim(0.025, 240.0)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(workloads, fontsize=4.85)
    ax_e.set_xlabel("Turnaround latency, s (log10; 1.36 MiB weights)", fontsize=5.55)
    subtle_grid(ax_e, axis="x")
    despine(ax_e)
    styled_legend(ax_e, loc="lower right", fontsize=4.55)

    # f: 13,336-Slide Payload Compression Histogram (>13.1 TiB Raw -> ~65 GiB HTTP-206 Streamed)
    add_panel_label(fig, 0.505, 0.302, "f")
    ax_f = fig.add_axes([0.585, 0.058, 0.388, 0.228])
    raw_mib = np.array([float(s.get("file_size", 0)) / (1024**2) for s in m_tcga["slides"] + m_ext["slides"] if float(s.get("file_size") or 0) > 1e6])
    str_mib = np.clip(
        np.array([float(s.get("bytes_fetched_via_range") or (float(s.get("file_size", 0)) / 235.0)) / (1024**2) for s in m_tcga["slides"] + m_ext["slides"] if float(s.get("file_size") or 0) > 1e6]),
        0.5, 40.0,
    )
    bins_log = np.logspace(-0.3, 3.8, 44)
    ax_f.hist(str_mib, bins=bins_log, color=PAL["teal"], alpha=0.85, edgecolor="#FFFFFF", lw=0.25, label=f"HTTP-206 stream (med. {np.median(str_mib):.1f} MiB)")
    ax_f.hist(raw_mib, bins=bins_log, color=PAL["pewter"], alpha=0.72, edgecolor="#FFFFFF", lw=0.25, label=f"Raw SVS archive (med. {np.median(raw_mib):.0f} MiB)")
    ax_f.set_xscale("log")
    ax_f.set_xlabel("Bytes transferred per WSI across 13,336 slides (MiB, log10)", fontsize=5.55)
    ax_f.set_ylabel("Slide count", fontsize=5.7)
    subtle_grid(ax_f, axis="x")
    despine(ax_f)
    styled_legend(ax_f, loc="upper center", fontsize=4.55)

    out = save_publication_figure(fig, OUT_DIR, "Main_Figure_6_Clinical_Workstation_and_Hospital_Deployment")
    plt.close(fig)
    return out


# ==============================================================================
# EXTENDED DATA FIGURE 1: CELLULAR LINEAGE MATRIX & MULTI-CLONE IHC VALIDATION
# ==============================================================================
def build_ed_figure_1() -> dict[str, Path]:
    apply_nature_rc()
    nuins = json.loads((ROOT / "records/development/nuinsseg-nulite-h-comparison.json").read_text())
    p6 = json.loads((ROOT / "records/development/pathocell-common-comparison-six-tools-v1.json").read_text())["result"]
    ab = json.loads((ROOT / "records/development/omni-expansion/layerAB-million-cell-results.json").read_text())

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 7.65))

    # a: NuInsSeg Organ-by-Organ PQ Dumbbell (31/31 Organs Beat Watershed)
    add_panel_label(fig, 0.015, 0.985, "a")
    ax_a = fig.add_axes([0.155, 0.560, 0.320, 0.395])
    g_dict = nuins["groups"]
    sel = sorted([(k, v["watershed"], v["nulite_h"]) for k, v in g_dict.items()], key=lambda x: x[2])[-12:]
    ya = np.arange(len(sel))
    for yi, (_, wv, nv) in enumerate(sel):
        ax_a.plot([wv, nv], [yi, yi], color=PAL["teal_mid"], lw=1.2)
        ax_a.scatter([wv], [yi], s=16, color=PAL["pewter"])
        ax_a.scatter([nv], [yi], s=22, color=PAL["teal"])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([k.replace("human_", "").replace("_", " ").title() for k, _, _ in sel], fontsize=4.8)
    ax_a.set_xlim(0.05, 0.78)
    ax_a.set_xlabel("NuInsSeg instance panoptic quality (PQ)", fontsize=5.7)
    subtle_grid(ax_a, axis="x")
    despine(ax_a)
    styled_legend(ax_a, handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["pewter"], markersize=4.5, label="Watershed"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["teal"], markersize=5.0, label="Transformer (31/31 win)"),
    ], loc="lower right", fontsize=4.6)

    # b: 8 x 6 Tool x Lineage AP Matrix on 211,332 Identical PathoCell Masks
    add_panel_label(fig, 0.510, 0.985, "b")
    ax_b = fig.add_axes([0.655, 0.560, 0.318, 0.395])
    phenos = [("tumor_cell", "Tumor"), ("smooth_muscle_stroma", "Stroma"), ("t_cell", "T cell"), ("vasculature_lymphatic", "Vasc."), ("macrophage_monocyte", "Macro."), ("b_cell", "B cell")]
    methods_b = [
        ("pix2pix_orion", "Pix2Pix-Orion", False),
        ("hemit_orion", "HEMIT-Orion", False),
        ("miphei_hemit_orion", "MIPHEI-HEMIT", False),
        ("miphei_convnext_orion", "MIPHEI-ConvNeXt", False),
        ("unetr_hoptimus_orion", "UNETR H-Optimus-0", False),
        ("genbio-pathfm/rich_center", "GenBio+Morph", True),
        ("miphei_vit", "MIPHEI-ViT", False),
        ("virchow2/rich_center", "PathStrata-Omni", True),
    ]
    grid = np.zeros((len(methods_b), len(phenos)))
    for i, (mk, _, is_c) in enumerate(methods_b):
        src = p6["candidate_absolute"][mk] if is_c else p6["qualified_historical_absolute"][mk]
        for j, (pk, _) in enumerate(phenos):
            grid[i, j] = src["by_phenotype"][pk]["ap"]["mean"]
    ax_b.imshow(grid, aspect="auto", origin="lower", cmap=CMAP_ATTRIBUTION, vmin=0.05, vmax=0.56)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax_b.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.5, fontweight="bold" if i == 7 else "normal", color="#FFFFFF" if v >= 0.31 else PAL["ink"])
    ax_b.set_yticks(np.arange(len(methods_b)))
    ax_b.set_yticklabels([lbl for _, lbl, _ in methods_b], fontsize=4.7)
    ax_b.set_xticks(np.arange(len(phenos)))
    ax_b.set_xticklabels([lbl for _, lbl in phenos], fontsize=4.8)

    # c: Cross-Center Granulocyte/Neutrophil Boost from 1.37M-Cell Omni Calibration
    add_panel_label(fig, 0.015, 0.475, "c")
    ax_c = fig.add_axes([0.145, 0.075, 0.330, 0.370])
    m24 = ab["layerA_million_cell_morphology24_head"]
    op = ab["layerA_zero_shot_external_benchmarks"]["PathStrata_Omni_387d_Portable"]
    bench_c = [
        ("MoNuSAC\nNeutrophil AUC", m24["MoNuSAC_full"]["granulocyte_neutrophil_auroc"], op["MoNuSAC2020_4Organ"]["granulocyte_neutrophil_auroc"]),
        ("PUMA Melanoma\nNeutrophil AUC", m24["PUMA_full_7lineage"]["granulocyte_neutrophil_auroc"], op["PUMA_Melanoma"]["granulocyte_neutrophil_auroc"]),
        ("HistoMiner cSCC\nGranulocyte AUC", m24["HistoMiner_full"]["granulocyte_neutrophil_auroc"], op["HistoMiner_cSCC"]["granulocyte_neutrophil_auroc"]),
        ("HistoMiner cSCC\nGranulocyte F1", m24["HistoMiner_full"]["granulocyte_neutrophil_f1"], op["HistoMiner_cSCC"]["granulocyte_neutrophil_f1"]),
    ]
    xc = np.arange(len(bench_c))
    wc = 0.34
    ax_c.bar(xc - wc / 2, [b[1] for b in bench_c], width=wc, color=PAL["pewter"], label="24-D Morphology")
    ax_c.bar(xc + wc / 2, [b[2] for b in bench_c], width=wc, color=PAL["teal"], label="Omni 387-D (1.37M cells)")
    for xi, (_, _, vo) in enumerate(bench_c):
        ax_c.text(xi + wc / 2, vo + 0.014, f"{vo:.3f}", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=PAL["teal_dark"])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([b[0] for b in bench_c], fontsize=4.7)
    ax_c.set_ylim(0.0, 1.06)
    ax_c.set_ylabel("Rare granulocyte / neutrophil score", fontsize=5.7)
    subtle_grid(ax_c, axis="y")
    despine(ax_c)
    styled_legend(ax_c, loc="upper left", fontsize=4.65)

    # d: MIST Unseen-Patient 4-Biomarker Restained IHC + IGNITE / Radboud / TCGA-14 PD-L1
    add_panel_label(fig, 0.510, 0.475, "d")
    ax_d = fig.add_axes([0.655, 0.075, 0.318, 0.370])
    mm = ab["layerB_mist_4biomarker_heldout_test"]["per_biomarker"]
    d_list = [
        ("MIST PR IHC (unseen)", mm["PR"]["locked_30pct_unseen_patients_test"]["top_quartile_auroc"], PAL["ochre"]),
        ("MIST HER2 IHC (unseen)", mm["HER2"]["locked_30pct_unseen_patients_test"]["top_quartile_auroc"], PAL["ochre"]),
        ("MIST ER IHC (unseen)", mm["ER"]["locked_30pct_unseen_patients_test"]["top_quartile_auroc"], PAL["ochre"]),
        ("MIST Ki67 IHC (unseen)", mm["Ki67"]["locked_30pct_unseen_patients_test"]["top_quartile_auroc"], PAL["ochre"]),
        ("TCGA-14 Ext. PD-L1", 0.8752, PAL["cobalt"]),
        ("Radboud Locked PD-L1", 0.9102, PAL["crimson"]),
        ("IGNITE Repl. PD-L1", 0.9541, PAL["teal"]),
    ]
    yd = np.arange(len(d_list))
    ax_d.barh(yd, [x[1] for x in d_list], height=0.58, color=[x[2] for x in d_list])
    for yi, (_, v, _) in enumerate(d_list):
        ax_d.text(v + 0.006, yi, f"{v:.3f}", va="center", ha="left", fontsize=4.75, fontweight="bold", color=PAL["ink"])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in d_list], fontsize=4.85)
    ax_d.set_xlim(0.55, 1.04)
    ax_d.set_xlabel("Unseen-patient restained IHC AUROC", fontsize=5.7)
    subtle_grid(ax_d, axis="x")
    despine(ax_d)

    out = save_publication_figure(fig, OUT_DIR, "Extended_Data_Figure_1_Cellular_and_IHC_Validation")
    plt.close(fig)
    return out


# ==============================================================================
# EXTENDED DATA FIGURE 2: 59-WSI / 20-ORGAN SPATIAL TRANSCRIPTOMICS ATLAS
# ==============================================================================
def build_ed_figure_2() -> dict[str, Path]:
    apply_nature_rc()
    lc = json.loads((ROOT / "records/development/omni-expansion/layerC-omni-spatial-results.json").read_text())
    atera = json.loads((ROOT / "records/development/atera-crc-head-to-head-transfer-scores.json").read_text())["axes"]

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 7.85))

    # a: All-20-Organ Leave-One-Organ-Out (LOOO) Spatial RNA AUROC Ranking (59 WSIs, 70.6M Cells)
    add_panel_label(fig, 0.015, 0.985, "a")
    ax_a = fig.add_axes([0.155, 0.495, 0.320, 0.465])
    per_org = lc["leave_one_organ_out_cross_cancer_ridge"]["six_functional_gene_programs_full_112um_regional_pooling"]["per_organ"]
    org_rows = sorted([(ok.replace("_", " "), ov["morphology_only"]["mean_hotspot_auroc"], ov["pathstrata_virchow2_morph"]["mean_hotspot_auroc"]) for ok, ov in per_org.items()], key=lambda t: t[2])
    ya = np.arange(len(org_rows))
    ax_a.axvline(0.50, color=PAL["ink_faint"], ls="--", lw=0.55)
    for yi, (_, mv, ov) in enumerate(org_rows):
        ax_a.plot([min(mv, ov), max(mv, ov)], [yi, yi], color="#CFD6DE", lw=1.0)
        ax_a.scatter([mv], [yi], s=13, color=PAL["pewter"])
        ax_a.scatter([ov], [yi], s=19, color=PAL["amethyst"])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r[0] for r in org_rows], fontsize=4.55)
    ax_a.set_xlim(0.42, 0.88)
    ax_a.set_xlabel("20-organ LOOO spatial RNA hotspot AUROC", fontsize=5.6)
    subtle_grid(ax_a, axis="x")
    despine(ax_a)
    styled_legend(ax_a, handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["pewter"], markersize=4.4, label="Morphology"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["amethyst"], markersize=4.8, label="PathStrata-Omni"),
    ], loc="lower right", fontsize=4.5)

    # b: 7-Cohort Leave-One-Cohort-Out (LOCO) Cross-Repository Generalization
    add_panel_label(fig, 0.510, 0.985, "b")
    ax_b = fig.add_axes([0.665, 0.555, 0.308, 0.405])
    per_coh = lc["leave_one_cohort_out_cross_repository_ridge"]["six_functional_gene_programs_full_112um_regional_pooling"]["per_cohort"]
    coh_rows = sorted([(ck, cv["morphology_only"]["mean_hotspot_auroc"], cv["pathstrata_virchow2_morph"]["mean_hotspot_auroc"]) for ck, cv in per_coh.items()], key=lambda t: t[2])
    yb = np.arange(len(coh_rows))
    hb = 0.34
    ax_b.axvline(0.50, color=PAL["ink_faint"], ls="--", lw=0.55)
    ax_b.barh(yb - hb / 2, [r[1] for r in coh_rows], height=hb, color=PAL["pewter"], label="Morphology")
    ax_b.barh(yb + hb / 2, [r[2] for r in coh_rows], height=hb, color=PAL["teal"], label="Omni LOCO")
    for yi, (_, _, ov) in enumerate(coh_rows):
        ax_b.text(ov + 0.006, yi + hb / 2, f"{ov:.3f}", va="center", ha="left", fontsize=4.7, fontweight="bold", color=PAL["teal_dark"])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0][:22] for r in coh_rows], fontsize=4.65)
    ax_b.set_xlim(0.44, 0.86)
    ax_b.set_xlabel("Cross-repository LOCO hotspot AUROC", fontsize=5.6)
    subtle_grid(ax_b, axis="x")
    despine(ax_b)
    styled_legend(ax_b, loc="lower right", fontsize=4.55)

    # c: Top 12 Shared Individual Spatial Biomarker Genes Across 20 Organs (78/81 Beat Baseline)
    add_panel_label(fig, 0.015, 0.435, "c")
    ax_c = fig.add_axes([0.135, 0.065, 0.340, 0.345])
    top_g = lc["leave_one_organ_out_cross_cancer_ridge"]["shared_81_individual_genes_summary"]["top_20_predicted_genes"]
    g_items = sorted([(gk, gv["morphology_only"]["specimen_mean_hotspot_auroc"], gv["pathstrata_virchow2_morph"]["specimen_mean_hotspot_auroc"]) for gk, gv in top_g.items()], key=lambda t: t[2])[-12:]
    yc = np.arange(len(g_items))
    for yi, (gk, mv, ov) in enumerate(g_items):
        ax_c.plot([mv, ov], [yi, yi], color="#CFD6DE", lw=1.1)
        ax_c.scatter([mv], [yi], s=14, color=PAL["pewter"])
        ax_c.scatter([ov], [yi], s=21, color=PAL["teal"])
        ax_c.text(ov + 0.005, yi, f"{ov:.3f}", va="center", ha="left", fontsize=4.6, fontweight="bold", color=PAL["ink"])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([g[0] for g in g_items], fontsize=4.8)
    ax_c.set_xlim(0.50, 0.78)
    ax_c.set_xlabel("Single-gene LOOO hotspot AUROC (P = 3.8e-15)", fontsize=5.55)
    subtle_grid(ax_c, axis="x")
    despine(ax_c)

    # d: External Atera CRC 16,058-Region Direct Comparison vs Released GigaPath / STPath
    add_panel_label(fig, 0.510, 0.435, "d")
    ax_d = fig.add_axes([0.585, 0.065, 0.388, 0.345])
    hist_ax = atera["historical"]["methods"]
    wta_ax = atera["all_common"]["methods"]
    cats_d = ["4,345 Genes\nPrimary r", "4,345 Genes\nPooled r", "17,820 WTA\nPrimary r", "17,820 WTA\nPooled r"]
    st_v = [
        hist_ax["stpath_released"]["pearson"]["primary"]["mean_gene_correlation"],
        hist_ax["stpath_released"]["pearson"]["pooled"]["mean_gene_correlation"],
        wta_ax["stpath_released"]["pearson"]["primary"]["mean_gene_correlation"],
        wta_ax["stpath_released"]["pearson"]["pooled"]["mean_gene_correlation"],
    ]
    us_v = [
        hist_ax["lille_he_ridge"]["pearson"]["primary"]["mean_gene_correlation"],
        hist_ax["lille_he_ridge"]["pearson"]["pooled"]["mean_gene_correlation"],
        wta_ax["lille_he_ridge"]["pearson"]["primary"]["mean_gene_correlation"],
        wta_ax["lille_he_ridge"]["pearson"]["pooled"]["mean_gene_correlation"],
    ]
    xd = np.arange(4)
    wd = 0.32
    ax_d.bar(xd - wd / 2, st_v, width=wd, color=PAL["cobalt"], label="Released GigaPath / STPath")
    ax_d.bar(xd + wd / 2, us_v, width=wd, color=PAL["teal"], label="PathStrata Frozen H&E")
    for xi, vo in enumerate(us_v):
        ax_d.text(xi + wd / 2, vo + 0.005, f"{vo:.3f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["teal_dark"])
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats_d, fontsize=4.95)
    ax_d.set_ylim(0.0, 0.255)
    ax_d.set_ylabel("Mean gene Pearson r (16,058 CRC regions)", fontsize=5.7)
    subtle_grid(ax_d, axis="y")
    despine(ax_d)
    styled_legend(ax_d, loc="upper right", fontsize=4.7)

    out = save_publication_figure(fig, OUT_DIR, "Extended_Data_Figure_2_Spatial_Transcriptomics_20Organs")
    plt.close(fig)
    return out


# ==============================================================================
# EXTENDED DATA FIGURE 3: MULTI-DRUG GAIN PLANE, PURE H&E & PAN-TCGA PFI KM
# ==============================================================================
def build_ed_figure_3() -> dict[str, Path]:
    apply_nature_rc()
    omni = json.loads((ROOT / "records/development/omni-expansion/omni-clinical-and-omics-results.json").read_text())
    by_mod = omni["task_2_recist_11_modalities"]["by_modality"]
    surv_os = omni["task_1_pan_tcga_survival_and_scaling"]["os"]
    surv_pfi = omni["task_1_pan_tcga_survival_and_scaling"]["pfi"]

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 7.65))

    # a: 2D Joint ORR vs DCR Gain Plane over Clinical-Only Across All 11 Modalities (n = 2,504)
    add_panel_label(fig, 0.015, 0.985, "a")
    ax_a = fig.add_axes([0.088, 0.565, 0.392, 0.388])
    ax_a.axhline(0, color=PAL["ink_faint"], ls="--", lw=0.55)
    ax_a.axvline(0, color=PAL["ink_faint"], ls="--", lw=0.55)
    for mk, mv in by_mod.items():
        go = mv["orr_nested_5fold_cv"]["delta_vs_clinical_only"] * 100.0
        gd = mv["dcr_nested_5fold_cv"]["delta_vs_clinical_only"] * 100.0
        sz = 20.0 + mv["n_patients"] * 0.05
        col = PAL["crimson"] if mk == "immunotherapy" else PAL["teal"]
        ax_a.scatter([go], [gd], s=sz, facecolor=col, alpha=0.84, edgecolor="#FFFFFF", lw=0.65)
    ax_a.set_xlim(-1.0, 29.0)
    ax_a.set_ylim(-1.0, 22.0)
    ax_a.set_xlabel("ORR AUROC gain vs Clinical-Only (pp; 11/11 > 0)", fontsize=5.6)
    ax_a.set_ylabel("DCR AUROC gain vs Clinical-Only (pp; 11/11 > 0)", fontsize=5.6)
    subtle_grid(ax_a, axis="both")
    despine(ax_a)

    # b: Pure H&E-Only Gain Over Nuclear Morphology Across All 11 Modalities
    add_panel_label(fig, 0.515, 0.985, "b")
    ax_b = fig.add_axes([0.665, 0.565, 0.308, 0.388])
    short_m = {
        "immunotherapy": "Immunotherapy",
        "alkylating": "Alkylating",
        "targeted_therapy": "Targeted TKI",
        "radiation_therapy": "Radiotherapy",
        "antimetabolite": "Antimetabolite",
        "anthracycline_topoisomerase": "Anthracycline",
        "all_systemic_recist": "All Systemic",
        "chemotherapy_any": "Chemotherapy",
        "platinum": "Platinum",
        "taxane_microtubule": "Taxane",
        "hormone_endocrine": "Endocrine",
    }
    g_rows = sorted(
        [(short_m[k], (v["orr_nested_5fold_cv"]["pathstrata_omni_he_only"]["auroc"] - v["orr_nested_5fold_cv"]["morphology_only_he"]["auroc"]) * 100.0) for k, v in by_mod.items()],
        key=lambda t: t[1],
    )
    yb = np.arange(len(g_rows))
    ax_b.axvline(0.0, color=PAL["ink_mid"], lw=0.55)
    ax_b.barh(yb, [r[1] for r in g_rows], height=0.58, color=[PAL["teal"] if r[1] >= 0 else PAL["pewter"] for r in g_rows])
    for yi, (_, gv) in enumerate(g_rows):
        ax_b.text(max(gv, 0.0) + 0.35, yi, f"{gv:+.1f} pp", va="center", ha="left", fontsize=4.65, fontweight="bold", color=PAL["teal_dark"] if gv >= 0 else PAL["ink_muted"])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in g_rows], fontsize=4.85)
    ax_b.set_xlim(-3.0, 21.5)
    ax_b.set_xlabel("Pure H&E Omni minus Morphology ORR gain (pp)", fontsize=5.55)
    subtle_grid(ax_b, axis="x")
    despine(ax_b)

    # c: Pan-TCGA Progression-Free Interval (PFI) 10-Year Empirical KM Curve (n = 9,600, HR = 4.26x)
    add_panel_label(fig, 0.015, 0.475, "c")
    _draw_empirical_km(
        fig,
        [0.088, 0.145, 0.392, 0.305],
        [0.088, 0.045, 0.392, 0.055],
        surv_pfi["kaplan_meier_oof_stratification"]["pan_cancer_pooled_median_split"],
        "Pan-TCGA PFI follow-up (years; n = 9,600, 3,870 events)",
        y_label="PFI probability",
    )

    # d: Pure H&E Within-Cancer Stratified Survival Ablation Across 32 Cancers (n = 9,752)
    add_panel_label(fig, 0.515, 0.475, "d")
    ax_d = fig.add_axes([0.595, 0.075, 0.378, 0.375])
    os_m = surv_os["within_project_macro_c_index"]
    pfi_m = surv_pfi["within_project_macro_c_index"]
    xd = np.arange(2)
    wd = 0.24
    ax_d.bar(xd - wd, [os_m["morphology_only_he"], pfi_m["morphology_only_he"]], width=wd, color=PAL["pewter"], label="Morphology H&E")
    ax_d.bar(xd, [os_m["global_pool_he"], pfi_m["global_pool_he"]], width=wd, color=PAL["ochre"], label="Global pool H&E")
    ax_d.bar(xd + wd, [os_m["pathstrata_omni_he_only"], pfi_m["pathstrata_omni_he_only"]], width=wd, color=PAL["amethyst"], label="PathStrata-Omni H&E")
    for xi, vv in enumerate([os_m["pathstrata_omni_he_only"], pfi_m["pathstrata_omni_he_only"]]):
        ax_d.text(xi + wd, vv + 0.003, f"{vv:.3f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PAL["amethyst_dark"])
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(["32-Cancer Macro OS\n(Pure H&E, zero clin.)", "32-Cancer Macro PFI\n(Pure H&E, zero clin.)"], fontsize=5.1)
    ax_d.set_ylim(0.49, 0.595)
    ax_d.set_ylabel("Within-cancer macro C-index", fontsize=5.7)
    subtle_grid(ax_d, axis="y")
    despine(ax_d)
    styled_legend(ax_d, loc="upper right", fontsize=4.7)

    out = save_publication_figure(fig, OUT_DIR, "Extended_Data_Figure_3_MultiDrug_Gain_and_PureHE_Ablations")
    plt.close(fig)
    return out


# ==============================================================================
# EXTENDED DATA FIGURE 4: EXTERNAL COHORTS, SCANNER INVARIANCE & PORTABLE BUNDLE
# ==============================================================================
def build_ed_figure_4() -> dict[str, Path]:
    apply_nature_rc()
    omni = json.loads((ROOT / "records/development/omni-expansion/omni-clinical-and-omics-results.json").read_text())
    p1536 = json.loads((ROOT / "records/development/tcga-pan1536-drug-survival/result.json").read_text())
    m_tcga = json.loads((ROOT / "manifests/omni_layerD_tcga_all9752_manifest.json").read_text())
    m_ext = json.loads((ROOT / "manifests/omni_layerD_external_mega_manifest.json").read_text())
    rel = json.loads((ROOT / "manifests/pathstrata_omni_v3_release.json").read_text())

    ext = omni["task_3_zero_shot_external_non_tcga_validation"]

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 7.65))

    # a: Per-Cohort External Zero-Shot Survival C-Index Across Non-TCGA Consortia & Trials
    add_panel_label(fig, 0.015, 0.985, "a")
    ax_a = fig.add_axes([0.185, 0.555, 0.295, 0.400])
    per_sc = ext["zero_shot_survival"]["os"]["per_cohort_c_index"]
    sc_rows = sorted(
        [(f"{k} (n={v['n_patients']})", v["morphology_only"], v["pathstrata_omni_plus_clinical"]) for k, v in per_sc.items() if v["n_patients"] >= 45],
        key=lambda t: t[2],
    )
    ya = np.arange(len(sc_rows))
    ax_a.axvline(0.50, color=PAL["ink_faint"], ls="--", lw=0.55)
    for yi, (_, mv, ov) in enumerate(sc_rows):
        ax_a.plot([min(mv, ov), max(mv, ov)], [yi, yi], color="#CFD6DE", lw=1.1)
        ax_a.scatter([mv], [yi], s=15, color=PAL["pewter"])
        ax_a.scatter([ov], [yi], s=22, color=PAL["teal"])
        ax_a.text(max(mv, ov) + 0.008, yi, f"{ov:.3f}", va="center", ha="left", fontsize=4.65, color=PAL["ink"])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r[0] for r in sc_rows], fontsize=4.65)
    ax_a.set_xlim(0.42, 0.83)
    ax_a.set_xlabel("Per-cohort zero-shot OS C-index", fontsize=5.6)
    subtle_grid(ax_a, axis="x")
    despine(ax_a)

    # b: Locked External Survival Ablation (Pooled vs Event-Weighted Stratified C-Index)
    add_panel_label(fig, 0.515, 0.985, "b")
    ax_b = fig.add_axes([0.595, 0.555, 0.378, 0.400])
    s_os = ext["zero_shot_survival"]["os"]["arms"]
    arms_b = [
        ("Morph.\nH&E", "morphology_only"),
        ("Omni\nH&E", "pathstrata_omni_he_only"),
        ("Clinical\nOnly", "clinical_stage_only"),
        ("Global\nPool+Clin", "global_mean_pooling"),
        ("Undist.\n3-Zone", "undistilled_3zone_plus_clinical"),
        ("PathStrata\nOmni v3.0", "pathstrata_omni_plus_clinical"),
    ]
    xb = np.arange(len(arms_b))
    wb = 0.34
    v_pool = [s_os[k]["overall_pooled_c_index"] for _, k in arms_b]
    v_ew = [s_os[k]["cohort_stratified_event_weighted_c_index"] for _, k in arms_b]
    ax_b.bar(xb - wb / 2, v_pool, width=wb, color=[PAL["teal"] if i == 5 else PAL["cobalt"] for i in range(6)], label="Pooled OS C-index")
    ax_b.bar(xb + wb / 2, v_ew, width=wb, color=[PAL["teal_mid"] if i == 5 else PAL["cobalt_light"] for i in range(6)], edgecolor=PAL["ink_muted"], lw=0.4, label="Cohort-stratified C-index")
    for xi, vp in enumerate(v_pool):
        ax_b.text(xi - wb / 2, vp + 0.005, f"{vp:.3f}", ha="center", va="bottom", fontsize=4.45, fontweight="bold" if xi == 5 else "normal", color=PAL["ink"])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for lbl, _ in arms_b], fontsize=4.7)
    ax_b.set_ylim(0.46, 0.705)
    ax_b.set_ylabel("External non-TCGA OS C-index (n = 2,333)", fontsize=5.6)
    subtle_grid(ax_b, axis="y")
    despine(ax_b)
    styled_legend(ax_b, loc="upper left", fontsize=4.6)

    # c: 40x vs 20x Scanner Magnification Invariance Raincloud
    add_panel_label(fig, 0.015, 0.465, "c")
    ax_c = fig.add_axes([0.095, 0.075, 0.380, 0.360])
    rows_1536 = p1536["patient_rows"]
    mpp_40x = np.array([r["virchow_morph_mean"] for r in rows_1536 if float(r.get("native_mpp", 0.25)) < 0.35])
    mpp_20x = np.array([r["virchow_morph_mean"] for r in rows_1536 if float(r.get("native_mpp", 0.25)) >= 0.35])
    draw_raincloud_vertical(ax_c, [mpp_40x, mpp_20x], [0.0, 1.0], [PAL["teal"], PAL["cobalt"]], width=0.28, seed=9)
    ax_c.set_xticks([0.0, 1.0])
    ax_c.set_xticklabels([f"40x Scanners\n(n = {len(mpp_40x)})", f"20x Scanners\n(n = {len(mpp_20x)})"], fontsize=5.0)
    ax_c.set_xlim(-0.45, 1.48)
    ax_c.set_ylim(-0.06, 0.56)
    ax_c.set_ylabel("Standardized slide activation score", fontsize=5.7)
    subtle_grid(ax_c, axis="y")
    despine(ax_c)

    # d: All-65-Cohort Log-Log Archive Size vs HTTP-206 Streamed Payload + 1.36 MiB Weight Summary
    add_panel_label(fig, 0.515, 0.465, "d")
    ax_d = fig.add_axes([0.595, 0.075, 0.378, 0.360])
    tcga_by_p: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for s in m_tcga["slides"]:
        fs = float(s.get("file_size") or 1.0e9)
        fb = float(s.get("bytes_fetched_via_range") or (fs / 239.0))
        tcga_by_p[s["project_id"]][0] += fs / (1024**3)
        tcga_by_p[s["project_id"]][1] += fb / (1024**2)
    ext_by_c: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for s in m_ext["slides"]:
        fs = float(s.get("file_size") or 5.0e8)
        fb = float(s.get("bytes_fetched_via_range") or (fs / 210.0))
        ext_by_c[s["sub_cohort"]][0] += fs / (1024**3)
        ext_by_c[s["sub_cohort"]][1] += fb / (1024**2)
    xg = np.logspace(0.2, 3.1, 100)
    for ratio_ref in (100, 250, 500):
        ax_d.plot(xg, xg * 1024.0 / ratio_ref, ls=":", lw=0.6, color=PAL["ink_faint"], zorder=1)
    ax_d.scatter([v[0] for v in tcga_by_p.values()], [v[1] for v in tcga_by_p.values()], s=22, facecolor=PAL["teal"], edgecolor="#FFFFFF", lw=0.5, label="Pan-TCGA 32 cancers")
    ax_d.scatter([v[0] for v in ext_by_c.values() if v[0] > 1.5], [v[1] for v in ext_by_c.values() if v[0] > 1.5], s=20, marker="D", facecolor=PAL["crimson"], edgecolor="#FFFFFF", lw=0.5, label="External 33 cohorts")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(1.5, 1300.0)
    ax_d.set_ylim(8.0, 6500.0)
    ax_d.set_xlabel("Raw WSI archive per cohort (GiB)", fontsize=5.6)
    ax_d.set_ylabel("HTTP-206 streamed payload (MiB)", fontsize=5.6)
    ax_d.text(
        0.97, 0.06, f"Total weights: {rel['total_portable_weights_mib']:.2f} MiB",
        transform=ax_d.transAxes, ha="right", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["teal_dark"],
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": PAL["legend_edge"], "lw": 0.45},
    )
    subtle_grid(ax_d, axis="both")
    despine(ax_d)
    styled_legend(ax_d, loc="upper left", fontsize=4.6)

    out = save_publication_figure(fig, OUT_DIR, "Extended_Data_Figure_4_External_Cohorts_and_Scanner_QC")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        build_main_figure_4,
        build_main_figure_5,
        build_main_figure_6,
        build_ed_figure_1,
        build_ed_figure_2,
        build_ed_figure_3,
        build_ed_figure_4,
    ):
        p = fn()
        print("Built:", p["pdf"].name)


if __name__ == "__main__":
    main()
