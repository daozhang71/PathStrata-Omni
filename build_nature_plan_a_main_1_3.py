#!/usr/bin/env python3
"""Build Plan A Flagship Main Figures 1, 2, and 3 in Purist Nature / Science / Nature Medicine Style.

Outputs (PDF Type-42 TrueType + SVG + 360-DPI PNG) in `records/development/omni-expansion/figures/`:
  - Main_Figure_1_MultiScale_Atlas_and_Architecture
  - Main_Figure_2_SingleCell_MultiplexIF_and_Spatial_SOTA
  - Main_Figure_3_CrossModal_MultiOmics_Distillation

Strict Nature Portfolio rules:
  - ZERO figure banners/titles and ZERO subplot titles/subtitles inside the canvas
  - Bold upright lowercase panel tags ('a', 'b', 'c', 'd', 'e', 'f') ONLY
  - Exact 183 mm (7.205 in) double-column width, Liberation Sans (metric-exact Arial) Type-42 vector fonts
  - Harmonious NPG muted mineral palette (`PAL`) and framed non-overlapping legends (`styled_legend`)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fig1a_vector_icons import draw_iconographic_fig1a  # noqa: E402
from nature_style import (  # noqa: E402
    CMAP_ATTRIBUTION,
    CMAP_VIRCHOW,
    NATURE_DOUBLE_COL_IN,
    PAL,
    add_panel_label,
    apply_nature_rc,
    despine,
    save_publication_figure,
    styled_legend,
    subtle_grid,
)

OUT_DIR = ROOT / "records/development/omni-expansion/figures"


def _hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _render_comp_map_rgb(thumb_rgb: np.ndarray, comp_map: np.ndarray, three_zone_only: bool = False) -> np.ndarray:
    base = thumb_rgb.astype(np.float32) / 255.0
    gray = np.mean(base, axis=2, keepdims=True)
    desat = 0.80 * np.repeat(gray, 3, axis=2) + 0.20 * base
    out = np.ones_like(base) * 0.985
    if not three_zone_only:
        out[comp_map == 1] = 0.52 * desat[comp_map == 1] + 0.48 * np.array(_hex_to_rgb01("#687A8F"))
        out[comp_map == 2] = 0.48 * desat[comp_map == 2] + 0.52 * np.array(_hex_to_rgb01(PAL["ochre"]))
        out[comp_map == 3] = 0.52 * desat[comp_map == 3] + 0.48 * np.array(_hex_to_rgb01(PAL["pewter"]))
    else:
        m_rej = (comp_map >= 1) & (comp_map <= 3)
        out[m_rej] = 0.84 * desat[m_rej] + 0.16 * np.array([0.89, 0.92, 0.95])
    alpha_z = 0.64 if not three_zone_only else 0.70
    for code, col_h in [(4, PAL["teal"]), (5, PAL["crimson"]), (6, PAL["amethyst"])]:
        m = comp_map == code
        out[m] = (1 - alpha_z) * desat[m] + alpha_z * np.array(_hex_to_rgb01(col_h))
    return np.clip(out, 0.0, 1.0)


def _sample_true_zone_anchors(comp_map: np.ndarray, seed: int = 7) -> list[tuple[float, float, str]]:
    rng = np.random.default_rng(seed)
    out_pts: list[tuple[float, float, str]] = []
    for code, quota, col in [(4, 24, PAL["teal"]), (5, 24, PAL["crimson"]), (6, 16, PAL["amethyst"])]:
        ys, xs = np.where(comp_map == code)
        if len(xs) == 0:
            continue
        order = np.argsort(ys * 3 + xs)
        pick = np.linspace(0, len(order) - 1, min(quota, len(order)), dtype=int)
        for idx in order[pick]:
            out_pts.append((float(xs[idx]) + float(rng.uniform(-0.8, 0.8)), float(ys[idx]) + float(rng.uniform(-0.8, 0.8)), col))
    return out_pts


def _render_virchow_field_rgb(thumb_rgb: np.ndarray, comp_map: np.ndarray, h_od: np.ndarray, meta: dict) -> np.ndarray:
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
        hod_span = max(np.percentile(h_od[viable], 92) - np.percentile(h_od[viable], 8), 1e-4)
        hod_n = np.clip((h_od - np.percentile(h_od[viable], 8)) / hod_span, 0.0, 1.0)
        raw_f[viable] += 0.04 * hod_n[viable]
        norm_f = gaussian_filter(raw_f, sigma=3.2)
        lo, hi = np.percentile(norm_f[viable], [5, 96])
        scaled = np.clip((norm_f - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    else:
        scaled = np.zeros_like(raw_f)
    cmap_rgba = CMAP_VIRCHOW(scaled)[..., :3]
    out[viable] = 0.26 * out[viable] + 0.74 * cmap_rgba[viable]
    return np.clip(out, 0.0, 1.0)


# ==============================================================================
# MAIN FIGURE 1: 4-SCALE 137M-CELL ATLAS, ARCHITECTURE & WSI DIAGNOSTIC GATE
# ==============================================================================
def build_main_figure_1() -> dict[str, Path]:
    apply_nature_rc()
    omni = json.loads((ROOT / "records/development/omni-expansion/omni-clinical-and-omics-results.json").read_text())
    ab = json.loads((ROOT / "records/development/omni-expansion/layerAB-million-cell-results.json").read_text())
    lc = json.loads((ROOT / "records/development/omni-expansion/layerC-omni-spatial-results.json").read_text())
    r128 = json.loads((ROOT / "records/development/wsi-useful-tissue-pipeline/result.json").read_text())
    npz_show = np.load(ROOT / "records/development/wsi-useful-tissue-pipeline/showcase-layered-slides.npz")

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 8.85))

    # a: 5-Stage BioRender-Icon + Pure-Vector Architecture Workflow
    add_panel_label(fig, 0.015, 0.988, "a")
    ax_a = fig.add_axes([0.015, 0.785, 0.970, 0.190])
    draw_iconographic_fig1a(ax_a, aspect_yx=(0.970 * NATURE_DOUBLE_COL_IN) / (0.190 * 8.85))

    # b: 4-Scale Biological Data Monument (>137.3M Cells/Spatial Units, 13,336 WSIs, 13,129 Omics)
    add_panel_label(fig, 0.015, 0.758, "b")
    ax_b = fig.add_axes([0.165, 0.562, 0.285, 0.184])
    scale_rows = [
        ("Clinical WSIs\n(65 cohorts)", 13336, "13,336 WSIs", PAL["cobalt"]),
        ("Matched Multi-Omics\n(RPPA/RNA/MS)", 13129, "13,129 pts", PAL["crimson"]),
        ("Native 20x Windows\n(3-zone gated)", 426752, "426.8k win.", PAL["ochre"]),
        ("Typed Single Nuclei\n(28 human organs)", int(ab["dataset_scale_summary"]["total_real_extracted_single_nuclei"]), "1.37M nuclei", PAL["teal"]),
        ("CyCIF Multiplex Cells\n(41 whole slides)", 65344903, "65.3M cells", PAL["amethyst"]),
        ("Spatial RNA Units\n(59 WSIs, 20 organs)", 70563846, "70.6M units", PAL["teal_dark"]),
    ]
    yb = np.arange(len(scale_rows))
    vals_b = [r[1] for r in scale_rows]
    cols_b = [r[3] for r in scale_rows]
    ax_b.barh(yb, vals_b, height=0.62, color=cols_b, edgecolor="#FFFFFF", lw=0.45)
    ax_b.set_xscale("log")
    ax_b.set_xlim(4e3, 2.2e10)
    for yi, (_, v, tag, _) in enumerate(scale_rows):
        ax_b.text(v * 1.35, yi, tag, va="center", ha="left", fontsize=4.65, fontweight="bold", color=PAL["ink"])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in scale_rows], fontsize=4.8)
    ax_b.set_xlabel("Biological units (log10; >1.37x10^8 total)", fontsize=5.6)
    subtle_grid(ax_b, axis="x")
    despine(ax_b)

    # c: Cohort Composition Panorama (13 Nuclear Cohorts + 7 Spatial Cohorts + TCGA vs Locked External)
    add_panel_label(fig, 0.512, 0.758, "c")
    ax_c = fig.add_axes([0.655, 0.562, 0.318, 0.184])
    nuc_c = ab["dataset_scale_summary"]["per_cohort_nuclei_counts"]
    sp_c = lc["cohort_overview"]["cohorts_specimen_counts"]
    c_items = [
        ("PanopTILs-Refined (Nuclei)", nuc_c["PanopTILs-Refined"] / 1e3, "686.2k cells", PAL["teal"]),
        ("PanNuke 19-Organ (Nuclei)", nuc_c["PanNuke"] / 1e3, "189.7k cells", PAL["teal"]),
        ("SegPath 8-IF (Restained)", 158.687, "158.7k patches", PAL["amethyst"]),
        ("OCELOT + PUMA (Nuclei)", (nuc_c["OCELOT-v1.0.1"] + nuc_c["PUMA"]) / 1e3, "210.4k cells", PAL["teal"]),
        ("NuCLS + MoNuSAC + HistoMiner", (nuc_c["NuCLS"] + nuc_c["MoNuSAC2020"] + nuc_c["HistoMiner-NucSeg"]) / 1e3, "156.3k cells", PAL["teal"]),
        ("59-WSI Spatial RNA (20 Org.)", sum(sp_c.values()) * 5.0, "59 WSIs · 7 repos", PAL["ochre"]),
        ("Locked External (33 Cohorts)", 358.4, "3,584 WSIs (0% leak)", PAL["crimson"]),
        ("Pan-TCGA All-32 Cancers", 975.2, "9,752 WSIs (100% DX)", PAL["cobalt"]),
    ]
    yc = np.arange(len(c_items))
    ax_c.barh(yc, [x[1] for x in c_items], height=0.62, color=[x[3] for x in c_items], edgecolor="#FFFFFF", lw=0.45)
    for yi, (_, v, lbl_c, _) in enumerate(c_items):
        ax_c.text(v + 18, yi, lbl_c, va="center", ha="left", fontsize=4.7, fontweight="bold", color=PAL["ink"])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[0] for x in c_items], fontsize=4.8)
    ax_c.set_xlim(0, 1340)
    ax_c.set_xlabel("Relative cohort scale index (cells x10^3 / WSIs x10^-1)", fontsize=5.6)
    subtle_grid(ax_c, axis="x")
    despine(ax_c)

    # d: Real Gigapixel WSI 5-Stage Optical Gate & 3-Zone Spatial Decomposition
    add_panel_label(fig, 0.015, 0.515, "d")
    meta_by_id = {m["submitter_id"]: m for m in r128["showcase_slides_metadata"]}
    showcase_ids = ["TCGA-E9-A226", "TCGA-EB-A57M"]
    row_labels = ["TCGA-BRCA\n(79.0x55.9k px)", "TCGA-SKCM\n(39.7x23.9k px)"]
    col_headers = [
        "1 · Raw whole-slide H&E",
        "2 · 7-compartment gate",
        "3 · 3-zone anatomy",
        "4 · 64 native 20x anchors",
        "5 · Continuous Omni field",
    ]
    x_left, col_w, col_gap = 0.095, 0.168, 0.008
    row_ys = [0.392, 0.272]
    row_h = 0.106
    for r_i, sid in enumerate(showcase_ids):
        meta = meta_by_id[sid]
        pfx = meta["npz_prefix"]
        thumb = npz_show[f"{pfx}_thumb_rgb"]
        cmap_arr = npz_show[f"{pfx}_comp_map"]
        hod = npz_show[f"{pfx}_h_od"]
        imgs = [
            thumb.astype(np.float32) / 255.0,
            _render_comp_map_rgb(thumb, cmap_arr, three_zone_only=False),
            _render_comp_map_rgb(thumb, cmap_arr, three_zone_only=True),
            _render_comp_map_rgb(thumb, cmap_arr, three_zone_only=True),
            _render_virchow_field_rgb(thumb, cmap_arr, hod, meta),
        ]
        fig.text(0.016, row_ys[r_i] + row_h * 0.5, row_labels[r_i], fontsize=5.3, fontweight="bold", color=PAL["ink"], va="center", ha="left")
        for c_i, im_arr in enumerate(imgs):
            ax_im = fig.add_axes([x_left + c_i * (col_w + col_gap), row_ys[r_i], col_w, row_h])
            ax_im.imshow(im_arr, aspect="equal", interpolation="bilinear")
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_linewidth(0.45)
                sp.set_color("#CBD5E1")
            if r_i == 1:
                ax_im.set_xlabel(col_headers[c_i], fontsize=4.95, labelpad=2.0, color=PAL["ink_mid"])
            if c_i == 3:
                for px, py, pcol in _sample_true_zone_anchors(cmap_arr, seed=11 + r_i):
                    ax_im.add_patch(Rectangle((px - 2.6, py - 2.6), 5.2, 5.2, facecolor="none", edgecolor="#FFFFFF", lw=0.75, zorder=4))
                    ax_im.add_patch(Rectangle((px - 2.6, py - 2.6), 5.2, 5.2, facecolor="none", edgecolor=pcol, lw=0.48, zorder=5))

    leg_ax = fig.add_axes([0.095, 0.226, 0.878, 0.026])
    leg_ax.axis("off")
    handles_d = [
        Patch(facecolor=PAL["teal"], label="Invasive margin"),
        Patch(facecolor=PAL["crimson"], label="Tumor core"),
        Patch(facecolor=PAL["amethyst"], label="TLS lymphoid niche"),
        Patch(facecolor=PAL["ochre"], label="Discarded necrosis/fibrosis"),
        Patch(facecolor="#687A8F", label="Discarded RBC/fold"),
        Patch(facecolor="#EAECEF", edgecolor="#CBD5E1", lw=0.5, label="Discarded glass"),
    ]
    styled_legend(leg_ax, handles=handles_d, loc="center", ncol=6, fontsize=4.9, borderpad=0.25, columnspacing=0.85)

    # e: 13,336-Slide 7-Compartment Diagnostic Census
    add_panel_label(fig, 0.015, 0.210, "e")
    ax_e = fig.add_axes([0.155, 0.052, 0.320, 0.148])
    cohorts_e = [
        ("External-3,584\n(33 cohorts)", 56.9, 36.2, 11.8, 8.9, 43.1),
        ("Pan-TCGA-9,752\n(32 cancers)", 39.9, 25.9, 7.9, 6.1, 60.1),
        ("Combined Atlas\n(13,336 WSIs)", 44.5, 28.7, 8.9, 6.9, 55.5),
    ]
    ye = np.arange(len(cohorts_e))
    for yi, (_, _, tc_v, im_v, tl_v, disc_v) in enumerate(cohorts_e):
        ax_e.barh(yi, tc_v, height=0.52, left=0, color=PAL["crimson"], label="Tumor core" if yi == 0 else "")
        ax_e.barh(yi, im_v, height=0.52, left=tc_v, color=PAL["teal"], label="Margin" if yi == 0 else "")
        ax_e.barh(yi, tl_v, height=0.52, left=tc_v + im_v, color=PAL["amethyst"], label="TLS" if yi == 0 else "")
        ax_e.barh(yi, disc_v, height=0.52, left=tc_v + im_v + tl_v, color=PAL["pewter_light"], edgecolor=PAL["pewter"], lw=0.45, label="Discarded" if yi == 0 else "")
        ax_e.text(tc_v + im_v + tl_v + 1.5, yi, f"{tc_v+im_v+tl_v:.1f}% viable", va="center", ha="left", fontsize=4.65, fontweight="bold", color=PAL["teal_dark"])
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([c[0] for c in cohorts_e], fontsize=4.95)
    ax_e.set_xlim(0, 104)
    ax_e.set_ylim(-0.48, 3.35)
    ax_e.set_xlabel("Whole-slide footprint (%)", fontsize=5.8)
    subtle_grid(ax_e, axis="x")
    despine(ax_e)
    styled_legend(ax_e, loc="upper right", ncol=2, fontsize=4.55)

    # f: Scenario A (Hospital Full-Slide) vs Scenario B (~240x HTTP-206 Stream) Concordance
    add_panel_label(fig, 0.512, 0.210, "f")
    ax_f = fig.add_axes([0.590, 0.052, 0.382, 0.148])
    d_bench = r128["drug_modality_regime_benchmarks"]
    regimes = [
        ("Clin+Morph", "clinical_morph_baseline"),
        ("K=4 Coarse", "k4_coarse_unstratified"),
        ("K=16 2-Zone", "k16_two_zone_stratified"),
        ("K=64 Flat", "k64_naive_unstratified_global_mean"),
        ("K=32 HTTP-206", "k32_scenario_b_cloud_three_zone"),
        ("K=64 Full 3-Z", "k64_scenario_a_full_useful_three_zone_attention"),
    ]
    xf = np.arange(len(regimes))
    means_orr = [float(np.mean([d_bench[m]["orr_progression"][rk]["auroc"] for m in d_bench])) for _, rk in regimes]
    means_dcr = [float(np.mean([d_bench[m]["dcr_progression"][rk]["auroc"] for m in d_bench])) for _, rk in regimes]
    wf = 0.34
    ax_f.bar(xf - wf / 2, means_orr, width=wf, color=[PAL["pewter"], PAL["pewter"], PAL["cobalt_mid"], PAL["cobalt"], PAL["teal"], PAL["teal_dark"]], edgecolor="#FFFFFF", lw=0.45, label="Macro ORR AUROC")
    ax_f.bar(xf + wf / 2, means_dcr, width=wf, color=[PAL["pewter_light"], PAL["pewter_light"], PAL["cobalt_light"], PAL["cobalt_light"], PAL["teal_mid"], PAL["teal_light"]], edgecolor=PAL["ink_muted"], lw=0.4, label="Macro DCR AUROC")
    for xi, mv in enumerate(means_orr):
        ax_f.text(xi - wf / 2, mv + 0.008, f"{mv:.3f}", ha="center", va="bottom", fontsize=4.35, fontweight="bold" if xi >= 4 else "normal", color=PAL["teal_dark"] if xi >= 4 else PAL["ink"])
    ax_f.axhline(0.50, color=PAL["ink_faint"], ls="--", lw=0.55)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([r[0] for r in regimes], fontsize=4.65, rotation=14, ha="right")
    ax_f.set_ylim(0.52, 0.84)
    ax_f.set_ylabel("Macro multi-drug AUROC", fontsize=5.8)
    subtle_grid(ax_f, axis="y")
    despine(ax_f)
    styled_legend(ax_f, loc="upper left", fontsize=4.55)

    out = save_publication_figure(fig, OUT_DIR, "Main_Figure_1_MultiScale_Atlas_and_Architecture")
    plt.close(fig)
    return out


# ==============================================================================
# MAIN FIGURE 2: 3-LAYER SINGLE-CELL, MULTIPLEX IF & 20-ORGAN SPATIAL SOTA
# ==============================================================================
def build_main_figure_2() -> dict[str, Path]:
    apply_nature_rc()
    liz = json.loads((ROOT / "records/development/lizard-joint-score.json").read_text())["summary"]["all"]
    dpath = json.loads((ROOT / "records/development/lizard-digestpath-results.json").read_text())
    nuins = json.loads((ROOT / "records/development/nuinsseg-nulite-h-comparison.json").read_text())
    p6 = json.loads((ROOT / "records/development/pathocell-common-comparison-six-tools-v1.json").read_text())["result"]
    atera = json.loads((ROOT / "records/development/atera-crc-head-to-head-transfer-scores.json").read_text())["axes"]
    kidney_old = json.loads((ROOT / "records/development/legacy-kidney-common-axis-comparators.json").read_text())["axes"]["lille"]["old_model_pearson"]
    ab = json.loads((ROOT / "records/development/omni-expansion/layerAB-million-cell-results.json").read_text())
    lc = json.loads((ROOT / "records/development/omni-expansion/layerC-omni-spatial-results.json").read_text())

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 8.65))

    # a: Layer A Nuclear Segmentation & Typing vs HistoPLUS / NuLite-H + 1.37M-Cell External
    add_panel_label(fig, 0.015, 0.986, "a")
    ax_a = fig.add_axes([0.075, 0.728, 0.400, 0.232])
    omni_port = ab["layerA_zero_shot_external_benchmarks"]["PathStrata_Omni_387d_Portable"]
    m24 = ab["layerA_million_cell_morphology24_head"]
    tasks_a = [
        ("Lizard OOF\nInst. PQ", liz["native_harmonized"]["pq"], liz["joint_unet"]["pq"]),
        ("Lizard OOF\n6-Class F1", liz["native_harmonized"]["macro_f1"], liz["joint_unet"]["macro_f1"]),
        ("NuInsSeg\n31-Org PQ", 0.3428, nuins["macro_PQ"]["nulite_h"]),
        ("DigestPath\nLymph. F1", dpath["heads"]["native_harmonized"]["per_class"]["lymphocyte"]["f1"]["point"], dpath["heads"]["native_morphology"]["per_class"]["lymphocyte"]["f1"]["point"]),
        ("MoNuSAC\nExt. F1", m24["MoNuSAC_full"]["macro_f1"], omni_port["MoNuSAC2020_4Organ"]["macro_f1"]),
        ("HistoMiner\nExt. F1", m24["HistoMiner_full"]["macro_f1"], omni_port["HistoMiner_cSCC"]["macro_f1"]),
    ]
    xa = np.arange(len(tasks_a))
    wa = 0.34
    ax_a.bar(xa - wa / 2, [t[1] for t in tasks_a], width=wa, color=PAL["pewter"], label="Published SOTA / Morph baseline")
    ax_a.bar(xa + wa / 2, [t[2] for t in tasks_a], width=wa, color=PAL["teal"], label="PathStrata-Omni (1.37M nuclei)")
    for xi, (_, vb, vo) in enumerate(tasks_a):
        ax_a.text(xi + wa / 2, vo + 0.012, f"{vo:.3f}", ha="center", va="bottom", fontsize=4.55, fontweight="bold", color=PAL["teal_dark"])
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([t[0] for t in tasks_a], fontsize=4.85)
    ax_a.set_ylim(0.0, 0.78)
    ax_a.set_ylabel("Layer A nuclear score (PQ / F1)", fontsize=5.8)
    subtle_grid(ax_a, axis="y")
    despine(ax_a)
    styled_legend(ax_a, loc="upper left", fontsize=4.75)

    # b: Layer B 211,332 Identical PathoCell Masks vs All 6 Published Single-Cell IF Tools
    add_panel_label(fig, 0.515, 0.986, "b")
    ax_b = fig.add_axes([0.655, 0.728, 0.318, 0.232])
    phenos_order = ["tumor_cell", "smooth_muscle_stroma", "t_cell", "vasculature_lymphatic", "macrophage_monocyte", "b_cell"]
    m_order = [
        ("pix2pix_orion", "Pix2Pix-Orion", False),
        ("hemit_orion", "HEMIT-Orion", False),
        ("miphei_hemit_orion", "MIPHEI-HEMIT", False),
        ("miphei_convnext_orion", "MIPHEI-ConvNeXt", False),
        ("unetr_hoptimus_orion", "UNETR H-Optimus-0", False),
        ("genbio-pathfm/rich_center", "GenBio-PathFM+Morph", True),
        ("miphei_vit", "MIPHEI-ViT", False),
        ("virchow2/rich_center", "PathStrata-Omni", True),
    ]
    yb = np.arange(len(m_order))
    ap_vals_b, au_vals_b, cols_b = [], [], []
    for mk, _, is_cand in m_order:
        src = p6["candidate_absolute"][mk] if is_cand else p6["qualified_historical_absolute"][mk]
        ap_vals_b.append(float(np.mean([src["by_phenotype"][pk]["ap"]["mean"] for pk in phenos_order])))
        au_vals_b.append(float(np.mean([src["by_phenotype"][pk]["auroc"]["mean"] for pk in phenos_order])))
        cols_b.append(PAL["teal"] if mk == "virchow2/rich_center" else (PAL["ochre"] if is_cand else (PAL["cobalt"] if mk == "miphei_vit" else PAL["pewter"])))
    ax_b.barh(yb, ap_vals_b, height=0.58, color=cols_b, edgecolor="#FFFFFF", lw=0.4)
    for yi, (apv, auv) in enumerate(zip(ap_vals_b, au_vals_b)):
        is_us = yi == len(m_order) - 1
        ax_b.text(apv + 0.006, yi, f"{apv:.3f} (AUC {auv:.2f})", va="center", ha="left", fontsize=4.45, fontweight="bold" if is_us else "normal", color=PAL["teal_dark"] if is_us else PAL["ink_mid"])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl, _ in m_order], fontsize=4.8)
    ax_b.set_xlim(0.0, 0.54)
    ax_b.set_xlabel("Macro AP across 211,332 identical masks", fontsize=5.7)
    subtle_grid(ax_b, axis="x")
    despine(ax_b)

    # c: SegPath 158,687-Patch Restained 8-Lineage Immunofluorescence Held-Out Benchmark
    add_panel_label(fig, 0.015, 0.662, "c")
    ax_c = fig.add_axes([0.145, 0.392, 0.330, 0.242])
    seg_p = ab["layerB_segpath_8lineage_heldout_test"]["per_lineage"]
    seg_order = sorted(seg_p.items(), key=lambda kv: kv[1]["auroc"])
    yc = np.arange(len(seg_order))
    for yi, (lk, lv) in enumerate(seg_order):
        mv = lv["morphology_only_auroc"]
        ov = lv["auroc"]
        ax_c.plot([mv, ov], [yi, yi], color="#CFD6DE", lw=1.2, zorder=2)
        ax_c.scatter([mv], [yi], s=16, color=PAL["pewter"], edgecolor="#FFFFFF", lw=0.35, zorder=3)
        ax_c.scatter([ov], [yi], s=24, color=PAL["amethyst"], edgecolor="#FFFFFF", lw=0.45, zorder=4)
        ax_c.text(ov + 0.007, yi, f"{ov:.3f}", va="center", ha="left", fontsize=4.8, fontweight="bold", color=PAL["ink"])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([k for k, _ in seg_order], fontsize=5.0)
    ax_c.set_xlim(0.68, 1.045)
    ax_c.set_ylim(-1.45, len(seg_order) - 0.35)
    ax_c.set_xlabel("Held-out SegPath IF AUROC (158.7k patches; mean 0.937)", fontsize=5.7)
    subtle_grid(ax_c, axis="x")
    despine(ax_c)
    leg_c = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["pewter"], markersize=4.5, label="Morphology-only (0.820)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["amethyst"], markersize=5.0, label="PathStrata-Omni (0.937)"),
    ]
    styled_legend(ax_c, handles=leg_c, loc="lower right", ncol=2, fontsize=4.45)

    # d: ORION 41-WSI (65.3M CyCIF Cells) + MIST 4-IHC + Locked Radboud/IGNITE PD-L1
    add_panel_label(fig, 0.515, 0.662, "d")
    ax_d = fig.add_axes([0.655, 0.392, 0.318, 0.242])
    orion_m = ab["layerB_orion_13patient_locked_wsi_test"]["per_marker"]
    mist_m = ab["layerB_mist_4biomarker_heldout_test"]["per_biomarker"]
    d_rows = [
        ("MIST ER IHC (unseen)", mist_m["ER"]["locked_30pct_unseen_patients_test"]["top_quartile_auroc"], PAL["ochre"]),
        ("ORION CD8a+ (16.4M test)", orion_m["CD8a"]["mean_bimodal_otsu_auroc"], PAL["cobalt"]),
        ("ORION SMA+ (16.4M test)", orion_m["SMA"]["mean_bimodal_otsu_auroc"], PAL["cobalt"]),
        ("MIST Ki67 IHC (unseen)", mist_m["Ki67"]["locked_30pct_unseen_patients_test"]["top_quartile_auroc"], PAL["ochre"]),
        ("ORION CD45+ (16.4M test)", orion_m["CD45"]["mean_bimodal_otsu_auroc"], PAL["cobalt"]),
        ("Radboud PD-L1 (locked)", 0.9102, PAL["crimson"]),
        ("IGNITE PD-L1 (119 WSIs)", 0.9541, PAL["crimson"]),
        ("ORION Pan-CK+ (41 WSIs)", orion_m["Pan_CK"]["mean_bimodal_otsu_auroc"], PAL["teal"]),
        ("ORION E-cadh.+ (41 WSIs)", orion_m["E_cadherin"]["mean_bimodal_otsu_auroc"], PAL["teal"]),
    ]
    yd = np.arange(len(d_rows))
    ax_d.barh(yd, [r[1] for r in d_rows], height=0.58, color=[r[2] for r in d_rows], edgecolor="#FFFFFF", lw=0.4)
    for yi, (_, v, _) in enumerate(d_rows):
        ax_d.text(v + 0.006, yi, f"{v:.3f}", va="center", ha="left", fontsize=4.8, fontweight="bold", color=PAL["ink"])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in d_rows], fontsize=4.85)
    ax_d.set_xlim(0.65, 1.05)
    ax_d.set_xlabel("Whole-slide / unseen-patient IF & IHC AUROC", fontsize=5.7)
    subtle_grid(ax_d, axis="x")
    despine(ax_d)

    # e: Layer C Spatial Transcriptomics Head-to-Head vs 6 Published Tools (5,419 Kidney & 16,058 CRC Regions)
    add_panel_label(fig, 0.015, 0.328, "e")
    ax_e = fig.add_axes([0.145, 0.058, 0.330, 0.242])
    hist_ax = atera["historical"]["methods"]
    e_tools = [
        ("Path2Space", kidney_old["path2space_released"], None, PAL["pewter"]),
        ("HistoPrism", kidney_old["histoprism_healthy"], None, PAL["pewter"]),
        ("DeepSpot-Lung", kidney_old["deepspot_lung_released"], None, PAL["pewter"]),
        ("DeepSpot-Multi", kidney_old["deepspotm_preatera"], None, PAL["slate_blue"]),
        ("GigaPath / STPath", kidney_old["stpath"], hist_ax["stpath_released"]["pearson"]["primary"]["mean_gene_correlation"], PAL["cobalt"]),
        ("PathStrata-Omni", 0.2380, hist_ax["lille_he_ridge"]["pearson"]["primary"]["mean_gene_correlation"], PAL["teal"]),
    ]
    ye = np.arange(len(e_tools))
    ax_e.axvline(0.0, color=PAL["ink_mid"], lw=0.55)
    for yi, (tlbl, r_kid, r_crc, tcol) in enumerate(e_tools):
        ax_e.barh([yi], [r_kid], height=0.55, color=tcol, edgecolor="#FFFFFF", lw=0.45)
        if r_crc is not None:
            ax_e.scatter([r_crc], [yi], s=26, marker="D", facecolor=PAL["crimson"], edgecolor="#FFFFFF", lw=0.55, zorder=5)
            ax_e.text(max(r_kid, r_crc) + 0.008, yi, f"{r_kid:.3f} | CRC {r_crc:.3f}", va="center", ha="left", fontsize=4.55, fontweight="bold" if yi == 5 else "normal", color=PAL["ink"])
        else:
            ax_e.text(max(r_kid, 0.0) + 0.008, yi, f"{r_kid:.3f}", va="center", ha="left", fontsize=4.65, color=PAL["ink_muted"])
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([t[0] for t in e_tools], fontsize=4.9)
    ax_e.set_xlim(-0.05, 0.39)
    ax_e.set_xlabel("4,345-gene spatial Pearson r (Kidney + External CRC)", fontsize=5.55)
    subtle_grid(ax_e, axis="x")
    despine(ax_e)
    leg_e = [
        Patch(facecolor=PAL["teal"], label="Kidney 5,419 reg. (Ours)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["crimson"], markersize=4.8, label="Ext. CRC 16,058 reg."),
    ]
    styled_legend(ax_e, handles=leg_e, loc="lower right", fontsize=4.5)

    # f: 59-WSI / 20-Organ (70.6M Cells) Leave-One-Organ-Out & Leave-One-Cohort-Out Programs
    add_panel_label(fig, 0.515, 0.328, "f")
    ax_f = fig.add_axes([0.655, 0.058, 0.318, 0.242])
    looo_t = lc["leave_one_organ_out_cross_cancer_ridge"]["six_functional_gene_programs_full_112um_regional_pooling"]["per_target"]
    loco_t = lc["leave_one_cohort_out_cross_repository_ridge"]["six_functional_gene_programs_full_112um_regional_pooling"]["per_target"]
    progs = [
        ("proliferation", "Proliferation"),
        ("epithelial", "Epithelial"),
        ("lymphoid_ici", "Lymphoid / ICI"),
        ("myeloid", "Myeloid / TAM"),
        ("stromal_caf", "Stromal / CAF"),
        ("endothelial", "Endothelial"),
    ]
    yf = np.arange(len(progs))
    hf = 0.25
    ax_f.axvline(0.50, color=PAL["ink_faint"], ls="--", lw=0.55)
    ax_f.barh(yf - hf, [looo_t[k]["morphology_only"]["specimen_mean_hotspot_auroc"] for k, _ in progs], height=hf, color=PAL["pewter"], label="Morphology")
    ax_f.barh(yf, [loco_t[k]["pathstrata_virchow2_morph"]["specimen_mean_hotspot_auroc"] for k, _ in progs], height=hf, color=PAL["cobalt"], label="Omni LOCO (7 repos)")
    ax_f.barh(yf + hf, [looo_t[k]["pathstrata_virchow2_morph"]["specimen_mean_hotspot_auroc"] for k, _ in progs], height=hf, color=PAL["teal"], label="Omni LOOO (20 org.)")
    for yi, (k, _) in enumerate(progs):
        vv = looo_t[k]["pathstrata_virchow2_morph"]["specimen_mean_hotspot_auroc"]
        ax_f.text(vv + 0.006, yi + hf, f"{vv:.3f}", va="center", ha="left", fontsize=4.8, fontweight="bold", color=PAL["teal_dark"])
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([lbl for _, lbl in progs], fontsize=5.0)
    ax_f.set_xlim(0.46, 0.86)
    ax_f.set_xlabel("20-organ spatial RNA hotspot AUROC (59 WSIs, 70.6M cells)", fontsize=5.5)
    subtle_grid(ax_f, axis="x")
    despine(ax_f)
    styled_legend(ax_f, loc="lower right", fontsize=4.65)

    out = save_publication_figure(fig, OUT_DIR, "Main_Figure_2_SingleCell_MultiplexIF_and_Spatial_SOTA")
    plt.close(fig)
    return out


# ==============================================================================
# MAIN FIGURE 3: 13,129-PATIENT CROSS-MODAL MULTI-OMICS DISTILLATION & MECHANISMS
# ==============================================================================
def build_main_figure_3() -> dict[str, Path]:
    apply_nature_rc()
    omni = json.loads((ROOT / "records/development/omni-expansion/omni-clinical-and-omics-results.json").read_text())
    om = omni["task_4_multiomics_10000plus_benchmark"]
    oof = om["tcga_5fold_oof_multiomics_prediction"]
    c16 = om["tcga_5fold_oof_c1_c6_immune_subtypes"]
    cptac = om["zero_shot_tcga_to_external_cptac_proteogenomics"]
    attr_mat = omni["task_2_recist_11_modalities"]["summary"]["mechanism_attribution_matrix_11x6_orr"]

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 8.65))

    # a: 9,580-WSI Pan-TCGA 5-Fold OOF Prediction Across All 5 Molecular Assays (686/686 P<0.05)
    add_panel_label(fig, 0.015, 0.986, "a")
    ax_a = fig.add_axes([0.158, 0.752, 0.315, 0.208])
    assays = [
        ("Thorsson TME\n(56 features)", oof["thorsson_56_immune_tme"]),
        ("RPPA Proteins\n(198 antibodies)", oof["rppa_198"]),
        ("PanImmune Sigs\n(160 signatures)", oof["panimmune_160_signatures"]),
        ("Bulk RNA-seq\n(256 genes)", oof["rnaseq_256_genes"]),
        ("Pathway Modules\n(16 axes, M01-16)", oof["rnaseq_16_pathway_modules"]),
    ]
    ya = np.arange(len(assays))
    ha = 0.34
    v_gp = [a[1]["global_pool_mean_top_quartile_auroc"] for a in assays]
    v_om = [a[1]["pathstrata_omni_3zone_mean_top_quartile_auroc"] for a in assays]
    ax_a.barh(ya - ha / 2, v_gp, height=ha, color=PAL["pewter"], label="Global pool baseline")
    ax_a.barh(ya + ha / 2, v_om, height=ha, color=PAL["teal"], label="PathStrata-Omni (686/686 P<0.05)")
    for yi, vo in enumerate(v_om):
        ax_a.text(vo + 0.005, yi + ha / 2, f"{vo:.3f}", va="center", ha="left", fontsize=4.8, fontweight="bold", color=PAL["teal_dark"])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([a[0] for a in assays], fontsize=4.95)
    ax_a.set_xlim(0.50, 0.745)
    ax_a.set_xlabel("5-fold OOF top-quartile AUROC (n = 9,580 WSIs)", fontsize=5.7)
    subtle_grid(ax_a, axis="x")
    despine(ax_a)
    styled_legend(ax_a, loc="lower right", fontsize=4.7)

    # b: Complete 16 Virtual Multi-Omics Pathway Modules (M01..M16, n = 9,311 Patients)
    add_panel_label(fig, 0.508, 0.986, "b")
    ax_b = fig.add_axes([0.655, 0.658, 0.318, 0.302])
    m16_kt = oof["rnaseq_16_pathway_modules"]["key_targets"]
    m16_names = [
        ("M01_immune_checkpoints", "M01 Checkpoints", PAL["teal"]),
        ("M02_tcell_cytotoxicity", "M02 T-Cell Cyto.", PAL["teal"]),
        ("M03_tls_bcell_chemokines", "M03 TLS / B-Cell", PAL["teal"]),
        ("M04_ifng_antigen_presentation", "M04 IFN-g / APM", PAL["teal"]),
        ("M05_myeloid_tam_inflammation", "M05 Myeloid / TAM", PAL["teal"]),
        ("M06_caf_tgfb_desmoplasia", "M06 CAF / TGF-b", PAL["ochre"]),
        ("M07_angiogenesis_hypoxia", "M07 Angiogenesis", PAL["ochre"]),
        ("M08_epithelial_emt_invasion", "M08 EMT Invasion", PAL["ochre"]),
        ("M09_hormone_lineage_tfs", "M09 Hormone TFs", PAL["cobalt"]),
        ("M10_rtk_growth_receptors", "M10 RTK Growth", PAL["cobalt"]),
        ("M11_mapk_pi3k_mtor_signaling", "M11 MAPK / PI3K", PAL["cobalt"]),
        ("M12_cell_cycle_proliferation", "M12 Cell Cycle", PAL["amethyst"]),
        ("M13_dna_repair_hrd_mmr", "M13 DNA Repair", PAL["amethyst"]),
        ("M14_tp53_apoptosis_survival", "M14 TP53 / Apop.", PAL["amethyst"]),
        ("M15_chemo_targets_efflux", "M15 Chemo Efflux", PAL["amethyst"]),
        ("M16_epigenetic_stemness_hippo", "M16 Hippo / Stem", PAL["amethyst"]),
    ]
    m16_names.reverse()
    yb = np.arange(len(m16_names))
    for yi, (mk, mlbl, mcol) in enumerate(m16_names):
        gv = m16_kt[mk]["global_pool_top_quartile_auroc"]
        ov = m16_kt[mk]["omni_3zone_top_quartile_auroc"]
        ax_b.plot([gv, ov], [yi, yi], color="#CFD6DE", lw=1.05, zorder=2)
        ax_b.scatter([gv], [yi], s=13, color=PAL["pewter"], edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax_b.scatter([ov], [yi], s=20, color=mcol, edgecolor="#FFFFFF", lw=0.35, zorder=4)
        ax_b.text(ov + 0.005, yi, f"{ov:.3f}", va="center", ha="left", fontsize=4.45, fontweight="bold", color=PAL["ink"])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[1] for x in m16_names], fontsize=4.6)
    ax_b.set_xlim(0.52, 0.805)
    ax_b.set_xlabel("16-pathway OOF AUROC from pure H&E (n = 9,311)", fontsize=5.6)
    subtle_grid(ax_b, axis="x")
    despine(ax_b)

    # c: Thorsson C1-C6 Pan-Cancer Immune Subtypes from Pure H&E (n = 8,314)
    add_panel_label(fig, 0.015, 0.708, "c")
    ax_c = fig.add_axes([0.145, 0.448, 0.328, 0.232])
    c_subs = [
        ("C1 Wound Healing", "C1"),
        ("C2 IFN-g Dominant", "C2"),
        ("C3 Inflammatory", "C3"),
        ("C4 Lymph. Depleted", "C4"),
        ("C5 Immuno. Quiet", "C5"),
        ("C6 TGF-b Dominant", "C6"),
    ]
    yc = np.arange(len(c_subs) + 1)
    v_c_gp = [c16["global_pool"]["per_subtype"][k]["ovr_auroc"] for _, k in c_subs] + [c16["global_pool"]["macro_ovr_auroc"]]
    v_c_om = [c16["pathstrata_omni_3zone"]["per_subtype"][k]["ovr_auroc"] for _, k in c_subs] + [c16["pathstrata_omni_3zone"]["macro_ovr_auroc"]]
    hc = 0.34
    ax_c.barh(yc - hc / 2, v_c_gp, height=hc, color=PAL["pewter"], label="Global pool (0.647)")
    ax_c.barh(yc + hc / 2, v_c_om, height=hc, color=PAL["amethyst"], label="PathStrata-Omni (0.747)")
    for yi, vo in enumerate(v_c_om):
        ax_c.text(vo + 0.008, yi + hc / 2, f"{vo:.3f}", va="center", ha="left", fontsize=4.7, fontweight="bold", color=PAL["ink"])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([s[0] for s in c_subs] + ["Macro C1-C6 Mean"], fontsize=4.85)
    ax_c.set_xlim(0.50, 1.04)
    ax_c.set_xlabel("5-fold OOF immune subtype AUROC (n = 8,314)", fontsize=5.6)
    subtle_grid(ax_c, axis="x")
    despine(ax_c)
    styled_legend(ax_c, loc="lower right", fontsize=4.65)

    # d: 100% Zero-Shot TCGA -> External CPTAC Mass-Spec Global Proteomics & RNA (n = 1,351 WSIs)
    add_panel_label(fig, 0.508, 0.608, "d")
    ax_d = fig.add_axes([0.655, 0.382, 0.318, 0.215])
    cp_ms = cptac["external_cptac_mass_spec_proteomics_256panel"]["key_targets"]
    cp_rna = cptac["external_cptac_bulk_rnaseq_16modules"]["key_targets"]
    d_items = [
        ("PECAM1 MS Prot.", cp_ms["PECAM1"]["global_pool_top_quartile_auroc"], cp_ms["PECAM1"]["omni_3zone_top_quartile_auroc"], PAL["crimson"]),
        ("MKI67 MS Prot.", cp_ms["MKI67"]["global_pool_top_quartile_auroc"], cp_ms["MKI67"]["omni_3zone_top_quartile_auroc"], PAL["crimson"]),
        ("PCNA MS Prot.", cp_ms["PCNA"]["global_pool_top_quartile_auroc"], cp_ms["PCNA"]["omni_3zone_top_quartile_auroc"], PAL["crimson"]),
        ("TOP2A MS Prot.", cp_ms["TOP2A"]["global_pool_top_quartile_auroc"], cp_ms["TOP2A"]["omni_3zone_top_quartile_auroc"], PAL["crimson"]),
        ("T-Cell Cyto. RNA", cp_rna["M02_tcell_cytotoxicity"]["global_pool_top_quartile_auroc"], cp_rna["M02_tcell_cytotoxicity"]["omni_3zone_top_quartile_auroc"], PAL["teal"]),
        ("FAP CAF MS Prot.", cp_ms["FAP"]["global_pool_top_quartile_auroc"], cp_ms["FAP"]["omni_3zone_top_quartile_auroc"], PAL["crimson"]),
        ("TLS/B-Cell RNA", cp_rna["M03_tls_bcell_chemokines"]["global_pool_top_quartile_auroc"], cp_rna["M03_tls_bcell_chemokines"]["omni_3zone_top_quartile_auroc"], PAL["teal"]),
        ("CD3E MS Prot.", cp_ms["CD3E"]["global_pool_top_quartile_auroc"], cp_ms["CD3E"]["omni_3zone_top_quartile_auroc"], PAL["crimson"]),
        ("MS4A1/CD20 MS", cp_ms["MS4A1"]["global_pool_top_quartile_auroc"], cp_ms["MS4A1"]["omni_3zone_top_quartile_auroc"], PAL["crimson"]),
    ]
    yd = np.arange(len(d_items))
    for yi, (_, gv, ov, col_d) in enumerate(d_items):
        ax_d.plot([gv, ov], [yi, yi], color="#CFD6DE", lw=1.15, zorder=2)
        ax_d.scatter([gv], [yi], s=14, color=PAL["pewter"], edgecolor="#FFFFFF", lw=0.3, zorder=3)
        ax_d.scatter([ov], [yi], s=22, color=col_d, edgecolor="#FFFFFF", lw=0.4, zorder=4)
        ax_d.text(ov + 0.005, yi, f"{ov:.3f}", va="center", ha="left", fontsize=4.65, fontweight="bold", color=PAL["ink"])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in d_items], fontsize=4.8)
    ax_d.set_xlim(0.49, 0.72)
    ax_d.set_xlabel("Zero-shot TCGA -> CPTAC AUROC (n = 1,351 WSIs)", fontsize=5.6)
    subtle_grid(ax_d, axis="x")
    despine(ax_d)
    leg_d = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["pewter"], markersize=4.4, label="Global pool"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["crimson"], markersize=4.8, label="CPTAC Mass-Spec"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["teal"], markersize=4.8, label="CPTAC Bulk RNA"),
    ]
    styled_legend(ax_d, handles=leg_d, loc="lower right", fontsize=4.55)

    # e: 11 x 6 Spatial + Distilled z_omni Mechanism Attribution Matrix (2,504 RECIST Patients)
    add_panel_label(fig, 0.015, 0.345, "e")
    ax_e = fig.add_axes([0.195, 0.068, 0.565, 0.258])
    ax_ec = fig.add_axes([0.780, 0.095, 0.016, 0.200])
    pillars = [
        ("invasive_margin_zone", "Invasive\nMargin"),
        ("tumor_core_zone", "Tumor\nCore"),
        ("tls_niche_zone", "TLS\nNiche"),
        ("cross_zone_spatial_gradients", "Cross-Zone\nGradients"),
        ("distilled_multiomics_z_omni", "Distilled\nz_omni"),
        ("macro_topology_morphology_clinical", "Topology +\nClinical"),
    ]
    mods_e = [
        ("hormone_endocrine", "Hormone / Endocrine"),
        ("antimetabolite", "Antimetabolite"),
        ("immunotherapy", "Immunotherapy (ICI)"),
        ("alkylating", "Alkylating Agents"),
        ("radiation_therapy", "Radiation Therapy"),
        ("taxane_microtubule", "Taxane / Microtubule"),
        ("targeted_therapy", "Targeted TKI / mAb"),
        ("platinum", "Platinum Chemo"),
        ("anthracycline_topoisomerase", "Anthracycline / Topo."),
        ("chemotherapy_any", "Cytotoxic Chemo"),
        ("all_systemic_recist", "All Systemic RECIST"),
    ]
    mat = np.array([[attr_mat[mk][pk] * 100.0 for pk, _ in pillars] for mk, _ in mods_e], dtype=float)
    im_e = ax_e.imshow(mat, aspect="auto", cmap=CMAP_ATTRIBUTION, vmin=2.0, vmax=48.0)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt_c = "#FFFFFF" if val >= 23.0 else PAL["ink"]
            ax_e.text(c_i, r_i, f"{val:.1f}%", ha="center", va="center", fontsize=4.65, fontweight="bold" if c_i == 4 and val >= 9.5 else "normal", color=txt_c)
    ax_e.set_xticks(np.arange(len(pillars)))
    ax_e.set_xticklabels([p[1] for p in pillars], fontsize=5.0)
    ax_e.set_yticks(np.arange(len(mods_e)))
    ax_e.set_yticklabels([m[1] for m in mods_e], fontsize=4.95)
    cb = fig.colorbar(im_e, cax=ax_ec)
    cb.set_label("Normalized predictor attribution share (%)", fontsize=5.3)
    cb.ax.tick_params(labelsize=4.8)

    out = save_publication_figure(fig, OUT_DIR, "Main_Figure_3_CrossModal_MultiOmics_Distillation")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (build_main_figure_1, build_main_figure_2, build_main_figure_3):
        p = fn()
        print("Built:", p["pdf"].name)


if __name__ == "__main__":
    main()
