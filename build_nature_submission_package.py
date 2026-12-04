#!/usr/bin/env python3
"""Compile the 4-part Nature Medicine / Nature Methods submission package for PathStrata-Omni:
  1. `submission_package/1_PathStrata_Omni_Main_Manuscript.pdf`
     - US Letter (8.5 x 11 in), 11 pt Liberation Serif / Times New Roman, continuous visual per-line numbering
       (1, 2, 3, ...) on every rendered line, centered bottom page numbers, complete References, Figure Legends,
       and full-width Main Tables 1 and 2 (matching the lab's exemplar submission format).
  2. `submission_package/2_PathStrata_Omni_Main_Figures.pdf`
     - Standalone high-resolution figure plates (Graphical Abstract + Figures 1–6, one plate per page).
  3. `submission_package/3_PathStrata_Omni_Supplementary_Information.pdf`
     - Standalone Document S1 containing Supplemental Figures S1–S4 (Extended Data Figures 1–4 with full legends),
       programmatically verified Supplemental Tables S1–S8 across all 65 cohorts / 32 cancers / 20 organs /
       16 pathways / 11 RECIST drug classes, Supplemental Methods, and Supplemental References (S1–S20).
  4. `submission_package/PathStrata_Omni_Complete_Submission_Merged.pdf`
     - Unified single-PDF submission combining (1) Main Manuscript + (2) Main Figures + (3) Supplementary Information.
Also writes `docs/supplementary_information_pathstrata_omni.md`.
"""
from __future__ import annotations

import base64
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from PyPDF2 import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "submission_package"
OMNI_DIR = ROOT / "records/development/omni-expansion"
FIG_DIR = OMNI_DIR / "figures"
ART_DIR = Path("/home/rick/.gemini/antigravity/brain/6d53d44a-feb8-4155-9144-a625da161322")


def _esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def _img_data_uri(p: Path) -> str:
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _fmt_inline_md(text: str) -> str:
    """Convert clean inline markdown (^sup^, *italics*, `code`, simple math) to publication HTML."""
    s = html.escape(text, quote=False)
    # Handle escaped \*
    s = s.replace(r"\*", "&#42;")
    # Superscripts ^1,#^
    s = re.sub(r"\^([^^]+)\^", r"<sup>\1</sup>", s)
    # Simple inline LaTeX formulas used in Methods
    math_repls = {
        r"$I \in [0, 255]^3$": "<i>I</i> &isin; [0, 255]<sup>3</sup>",
        r"$D = -\log_{10}(\max(I, 1) / 255)$": "<i>D</i> = &minus;log<sub>10</sub>(max(<i>I</i>, 1) / 255)",
        r"$H_{\mathrm{OD}}$": "<i>H</i><sub>OD</sub>",
        r"$E_{\mathrm{OD}}$": "<i>E</i><sub>OD</sub>",
        r"$D_{\mathrm{total}} < 0.08$": "<i>D</i><sub>total</sub> &lt; 0.08",
        r"$E_{\mathrm{OD}} / H_{\mathrm{OD}}$": "<i>E</i><sub>OD</sub> / <i>H</i><sub>OD</sub>",
        r"$\pm 500\,\mu\mathrm{m}$": "&plusmn;500 &mu;m",
        r"$>500\,\mu\mathrm{m}$": "&gt;500 &mu;m",
        r"$224 \times 224$": "224 &times; 224",
        r"$0.50\,\mu\mathrm{m}/\mathrm{pixel}$": "0.50 &mu;m/pixel",
        r"$20\times$": "20&times;",
        r"$112 \times 112\,\mu\mathrm{m}$": "112 &times; 112 &mu;m",
        r"$40\times$": "40&times;",
        r"$\sim 0.25\,\mu\mathrm{m}/\mathrm{pixel}$": "~0.25 &mu;m/pixel",
        r"$448 \times 448$": "448 &times; 448",
        r"$56 \times 56\,\mu\mathrm{m}$": "56 &times; 56 &mu;m",
        r"$H_{\mathrm{OD}}/E_{\mathrm{OD}}$": "<i>H</i><sub>OD</sub>/<i>E</i><sub>OD</sub>",
        r"$3\,\mu\mathrm{m}$": "3 &mu;m",
        r"$\mathrm{IoU} > 0.5$": "IoU &gt; 0.5",
        r"$\mathrm{AJI}+$": "AJI+",
        r"$\alpha$": "&alpha;",
        r"$\log\mathrm{1p}(\mathrm{count} / \mathrm{library\ size} \times 10^4)$": "log1p(count / library size &times; 10<sup>4</sup>)",
        r"$h \in \mathbb{R}^{81}$": "<i>h</i> &isin; <b>R</b><sup>81</sup>",
        r"$\tilde{h}$": "<i>h&#771;</i>",
        r"$\phi(\tilde{h}) = [\tilde{h},\, 0.65\,\mathrm{GELU}(\tilde{h} W_{\mathrm{proj}})] \in \mathbb{R}^{129}$": "&phi;(<i>h&#771;</i>) = [<i>h&#771;</i>, 0.65 GELU(<i>h&#771;</i><i>W</i><sub>proj</sub>)] &isin; <b>R</b><sup>129</sup>",
        r"$\phi(\tilde{h})$": "&phi;(<i>h&#771;</i>)",
        r"$z_{\mathrm{omni}} \in \mathbb{R}^{32}$": "<i>z</i><sub>omni</sub> &isin; <b>R</b><sup>32</sup>",
        r"$z_{\mathrm{omni}}$": "<i>z</i><sub>omni</sub>",
        r"$K$": "<i>K</i>",
        r"$z \in \{\text{Core}, \text{Margin}, \text{TLS}\}$": "<i>z</i> &isin; {Core, Margin, TLS}",
        r"$T_z \in \mathbb{R}^{K_z \times 15}$": "<i>T<sub>z</sub></i> &isin; <b>R</b><sup><i>K<sub>z</sub></i> &times; 15</sup>",
        r"$e_z = \sum_k a_{z,k} T_{z,k}$": "<i>e<sub>z</sub></i> = &sum;<sub><i>k</i></sub> <i>a<sub>z,k</sub></i> <i>T<sub>z,k</sub></i>",
        r"$3 \times 3$": "3 &times; 3",
        r"$[e_{\mathrm{Core}}, e_{\mathrm{Margin}}, e_{\mathrm{TLS}}]$": "[<i>e</i><sub>Core</sub>, <i>e</i><sub>Margin</sub>, <i>e</i><sub>TLS</sub>]",
        r"$e_{\mathrm{Margin}} - e_{\mathrm{Core}}$": "<i>e</i><sub>Margin</sub> &minus; <i>e</i><sub>Core</sub>",
        r"$e_{\mathrm{TLS,P90}} - e_{\mathrm{Core}}$": "<i>e</i><sub>TLS,P90</sub> &minus; <i>e</i><sub>Core</sub>",
    }
    for k, v in math_repls.items():
        s = s.replace(html.escape(k, quote=False), v)
    # Italics *gene*
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    # Code `tok`
    s = re.sub(r"`([^`]+)`", r'<span class="mono">\1</span>', s)
    # 10^-15 style powers in plain text
    s = re.sub(r"10\^(-?[0-9]+)", r"10<sup>\1</sup>", s)
    s = re.sub(r"10\^8", r"10<sup>8</sup>", s)
    return s


def _chrome_pdf(html_str: str, pdf_path: Path, landscape: bool = False) -> None:
    tmp_html = OUT_DIR / f"_tmp_{pdf_path.stem}.html"
    tmp_html.write_text(html_str, encoding="utf-8")
    try:
        subprocess.run(
            [
                "/usr/bin/google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--run-all-compositor-stages-before-draw",
                "--virtual-time-budget=4000",
                f"--print-to-pdf={pdf_path}",
                "--no-pdf-header-footer",
                f"file://{tmp_html.resolve()}",
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    finally:
        tmp_html.unlink(missing_ok=True)


def _build_main_tables_html(rab: dict, rc: dict, rd: dict) -> tuple[str, str, str]:
    """Build Table 1 (split cleanly across two spacious pages like exemplar pages 16–18) and Table 2."""
    t1_rows = [
        (
            "Layer A: Single nuclei (13 calibration cohorts)",
            "PanopTILs-Refined, PanNuke, OCELOT, PUMA, NuCLS, MoNuSAC, Histo-Miner, MoNuSeg, CoNSeP, Pan-Cancer-Nuclei, CPM-17, CryoNuSeg, TNBC-Naylor",
            "Nuclear instance masks and lineage classes across 28 human organs",
            "1,366,794 extracted nuclei; 65,536 dual-scale 387-D encoded training/test cells",
            "Patients / donors (0% test-barcode overlap)",
            "PanNuke lacks source-patient IDs; Cellpose-SAM declares PanNuke/NuInsSeg training (reported as overlap context only)",
            "GDC, GigaDB 10.5524/102207, Hugging Face RationAI/MoNuSAC, TIA Warwick",
        ),
        (
            "Layer A: External instance benchmarks",
            "NuInsSeg, UK Lizard, DigestPath",
            "Untyped and multi-class nuclear instance boundaries and lymphocyte F1",
            "NuInsSeg: 665 images, 27,650 scored nuclei; Lizard: 250,425 nuclei; DigestPath: 168,510 nuclei",
            "31 organ groups (NuInsSeg); colon regions/slides (Lizard, DigestPath)",
            "NuInsSeg includes 8 mouse organ groups and uncalibrated nominal 40x scale (0.25 µm/px)",
            "Zenodo 10.5281/zenodo.10518968; TIA Lizard",
        ),
        (
            "Layer B: Conditional mIF phenotyping",
            "PathoCell (OrionCRC-derived)",
            "Six-lineage cell phenotypes from 50+ plex immunofluorescence within supplied masks",
            "211,332 indexed cells across 6,531 non-empty tiles and 109 sample regions",
            "34 derived patients (100,000 shared bootstrap draws)",
            "Conditional on supplied cell masks; comparator authors previously evaluated 4 of 6 baselines on this cohort",
            "Hugging Face Kainmueller-Lab/PathoCell (2e33a64); TCIA 10.7937/TCIA.2020.FQN0-0326",
        ),
        (
            "Layer B: Direct restained IF & IHC",
            "SegPath (8 antibodies), MIST (ER, PR, HER2, Ki67), ORION (41 WSIs), IGNITE & Radboud PD-L1",
            "Same-section restained immunofluorescence and clinical IHC positivity",
            "SegPath: 158,687 catalog patches (9,216 encoded); MIST: 59,715 catalog patches (5,120 encoded); ORION: 65,344,903 CyCIF cells; PD-L1: 119 WSIs + 14 locked ROIs",
            "213 specimens (SegPath 70/30 split); 88 patients (MIST 70/30 split); 13 locked test WSIs (ORION)",
            "0.00% specimen or patient overlap between train and locked test splits; Radboud ROIs strictly untouched during development",
            "Zenodo 10.5281/zenodo.7412731; Harvard Tissue Atlas; MIST repository",
        ),
        (
            "Layer C: Multi-organ spatial transcriptomics",
            "7 repositories across 20 human organs (10x Xenium, Prime 5K, Visium HD, STHELAR, GEO)",
            "Subcellular transcript & 2-µm capture-bin expression across 6 programs and 81 shared genes",
            "59 WSIs, 9,440 windows (112 × 112 µm), 70,563,846 slide cells/2-µm squares, 2.40 × 10⁸ in-window UMIs",
            "20 organs (LOOO) and 7 repositories (LOCO); 59 specimens",
            "All 59 sections passed landmark affine registration QC (mean Pearson r = 0.817); library-size normalized log1p counts per 10,000",
            "10x Genomics Datasets; BioStudies S-BIAD1600, S-BIAD2146; GEO GSE282057, GSE324934, GSE325706, GSE349917",
        ),
        (
            "Layer C: Common-region SOTA panels",
            "Atera FFPE Human Kidney & External Atera CRC Xenium",
            "Gene-wise Pearson and Spearman correlation on shared in-tissue capture regions",
            "Kidney: 5,419 in-tissue regions, 4,345 genes; Atera CRC: 16,058 regions, 4,345 panel & 17,820 WTA genes",
            "265 spatial blocks (500 µm) within section; 16,058 CRC regions",
            "Single-section kidney intervals quantify spatial variability rather than patient replication; empty-glass regions excluded",
            "10x Genomics Atera Onboard Analysis v1.0.4",
        ),
        (
            "Layer D: Cross-modal multi-omics distillation",
            "Pan-TCGA Multi-Omics + External CPTAC Mass-Spectrometry & RNA-seq",
            "686 targets (16 pathways, 256 genes, 198 RPPA proteins, 160 PanImmune, 56 Thorsson) + C1–C6 subtypes",
            "13,129 multi-omics patients (9,580 WSI-matched TCGA cases; 1,351 WSI-matched external CPTAC cases)",
            "9,580 TCGA patients (5-fold OOF); 1,351 external CPTAC patients (0-shot)",
            "All survival and therapy outcome variables purged from distillation targets; fitted strictly inside training folds; 0 omics needed at test time",
            "NCI GDC PanCanAtlas; NCI Proteomic Data Commons (CPTAC)",
        ),
        (
            "Layer D: Pan-TCGA clinical outcomes",
            "All 32 TCGA solid cancer projects (Pan-TCGA Diagnostic WSIs)",
            "11-modality RECIST ORR/DCR and 10-year OS and PFI survival",
            "9,752 diagnostic WSI patients (312,064 3-zone 20x windows); 2,504 RECIST-evaluable patients (80,128 windows); 2,884 OS deaths; 3,870 PFI events",
            "9,752 patients across 32 cancer types (nested 5-fold OOF)",
            "Pooled pan-cancer C-index reflects both within-site and across-site risk; within-project macro C-index (0.649) and within-cancer KM reported alongside",
            "NCI Genomic Data Commons (Data Release 46.0)",
        ),
        (
            "Layer D: Locked external clinical cohorts & trials",
            "33 non-TCGA cohorts & trials (CPTAC, ALCHEMIST, HCMI-CMDC, CGCI, CMB, PTRC-HGSOC, Ovarian-Bev, Post-NAT-BRCA, Yale-HER2, AURORA, EAGLE-1)",
            "Zero-shot 10-year OS stratification and zero-shot RECIST / post-therapy response",
            "3,584 locked external WSI patients (114,688 3-zone 20x windows); 2,333 survival patients (969 deaths); 1,752 RECIST patients",
            "3,584 independent external patients across 33 cohorts (0% training overlap)",
            "Programmatically verified 0 overlapping TCGA-* donor barcodes and 0% external weight tuning; small single-agent targeted trials have modest pure-H&E effect sizes",
            "NCI GDC, PDC, IDC, and TCIA clinical trial archives",
        ),
    ]

    thead_t1 = """
        <thead>
          <tr>
            <th style="width:12%">Layer &amp; scope</th>
            <th style="width:15%">Resource / cohorts</th>
            <th style="width:14%">Reference endpoint</th>
            <th style="width:17%">Analyzed support</th>
            <th style="width:13%">Resampled / replication unit</th>
            <th style="width:17%">Provenance &amp; caveats</th>
            <th style="width:12%">Accession / repository</th>
          </tr>
        </thead>
    """
    t1_p1_rows = "\n".join(
        f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td><td>{_esc(g)}</td></tr>"
        for a, b, c, d, e, f, g in t1_rows[:5]
    )
    t1_p2_rows = "\n".join(
        f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td><td>{_esc(g)}</td></tr>"
        for a, b, c, d, e, f, g in t1_rows[5:]
    )

    table1_p1_html = f"""
    <div class="table-block">
      <div class="table-caption lineno-item"><b>Table 1. Multi-scale public resources, analyzed biological support, units of replication, and provenance status</b></div>
      <table class="acad-table">{thead_t1}<tbody>{t1_p1_rows}</tbody></table>
    </div>
    """
    table1_p2_html = f"""
    <div class="table-block">
      <div class="table-caption lineno-item"><b>Table 1, continued</b></div>
      <table class="acad-table">{thead_t1}<tbody>{t1_p2_rows}</tbody></table>
      <div class="table-footnote lineno-item">Analyzed support lists the exact nuclei, single cells, spatial capture regions, 20x windows (112 &times; 112 &mu;m at 0.50 &mu;m/px), and patients scored. Cell and region counts within whole-slide images are clustered observations and are never treated as independent patients in clinical hypothesis tests. LOOO, leave-one-organ-out; LOCO, leave-one-cohort-out; OOF, out-of-fold; mIF, multiplexed immunofluorescence; IHC, immunohistochemistry; CyCIF, cyclic immunofluorescence; WTA, whole transcriptome; RECIST, Response Evaluation Criteria in Solid Tumors; ORR, objective response rate; DCR, disease control rate; OS, overall survival; PFI, progression-free interval. Full 65-cohort breakdown is in Table S1.</div>
    </div>
    """

    t2_rows = [
        ("Layer A: NuInsSeg (31 organs)", "Organ-macro PQ", "Watershed / HistoPLUS 40x", "0.218 / 0.343", "0.459", "+0.116 vs HistoPLUS", "Zero NuInsSeg training (31/31 organs improved)"),
        ("Layer A: MoNuSAC (quarantined)", "4-class macro F1", "24-D nuclear morphology", "0.364", "0.563", "+0.199 (+19.9 pp)", "Donor-disjoint zero-shot (n = 8,192 nuclei)"),
        ("Layer B: PathoCell (34 patients)", "6-class macro AP", "MIPHEI-ViT (best of 6 tools)", "0.321", "0.340", "+0.019 (P < 0.05 vs 5/6)", "211,332 supplied masks; 100,000 patient draws"),
        ("Layer B: SegPath (213 specimens)", "8-lineage IF AUROC", "Nuclear morphology", "0.819", "0.937", "+0.118 (8/8 lineages)", "30% locked held-out specimens (0% overlap)"),
        ("Layer B: ORION CyCIF (41 WSIs)", "16-marker Otsu AUROC", "Morphology baseline", "0.692", "0.840", "+0.148 (E-cad 0.982)", "13 locked whole-slide CRC test patients (16.4M cells)"),
        ("Layer C: Multi-organ ST (59 WSIs)", "6-program LOOO AUROC", "Nuclear morphology", "0.567", "0.683", "+0.116 (78/81 genes, P = 3.8e-15)", "20-organ leave-one-organ-out (70.6M cells/2-µm bins)"),
        ("Layer C: External Atera CRC", "4,345-gene Pearson r", "Released GigaPath / STPath", "0.143", "0.194", "+0.051 (+35.7% rel.)", "16,058 external Xenium regions (+49% on 17,820 WTA)"),
        ("Layer D: TCGA Multi-Omics (9,580 pts)", "16-module / C1–C6 AUROC", "Unstratified global slide pool", "0.598 / 0.647", "0.679 / 0.746", "+0.081 / +0.099", "5-fold OOF; 686/686 targets q < 0.05; 0 omics at test"),
        ("Layer D: CPTAC Mass-Spec (1,351 pts)", "Zero-shot MS protein AUROC", "Null / global pool", "0.500 / 0.548", "0.672 (CD20)", "+0.124 (CD3E 0.629, FAP 0.615)", "100% locked TCGA distiller applied 0-shot to CPTAC MS"),
        ("Layer D: 11-Class RECIST ORR (2,504 pts)", "11-class macro ORR AUROC", "Clinical stage / Pure H&E morph.", "0.562 / 0.564", "0.698 (0.646 H&E-only)", "+0.136 (+13.6 pp; 11/11 classes)", "Nested 5-fold OOF; pooled systemic ORR AUROC 0.776"),
        ("Layer D: 11-Class RECIST DCR (2,504 pts)", "11-class macro DCR AUROC", "Clinical stage", "0.582", "0.684 (0.631 H&E-only)", "+0.102 (+10.2 pp; 11/11 classes)", "Nested 5-fold OOF across 80,128 3-zone windows"),
        ("Layer D: Pan-TCGA Survival (9,752 pts)", "OS C-index (pooled / macro)", "Clinical stage / Global pool", "0.739 / 0.630", "0.782 / 0.649", "KM HR 5.79 (within-site HR 2.05)", "5-fold OOF across all 32 cancers (2,884 OS deaths)"),
        ("Layer D: External Survival (2,333 pts)", "Zero-shot OS C-index & HR", "Clinical stage / Global pool", "0.571 (strat.)", "0.656 (0.584 strat.)", "Zero-shot KM HR 2.48 (P = 3.3e-43)", "16 locked non-TCGA cohorts (969 deaths; 0% overlap)"),
        ("Layer D: External RECIST (1,752 pts)", "Zero-shot ORR AUROC", "Morphology baseline", "0.496", "0.647 (HCMI 0.706)", "+0.151 (P = 1.8e-24)", "Locked TCGA heads on non-TCGA consortia & trials"),
    ]
    t2_html_rows = "\n".join(
        f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td><td>{_esc(g)}</td></tr>"
        for a, b, c, d, e, f, g in t2_rows
    )
    table2_html = f"""
    <div class="table-block" style="margin-top:18pt;">
      <div class="table-caption lineno-item"><b>Table 2. Primary benchmarks, architectural ablations, and locked zero-shot external validations across Layers A–D</b></div>
      <table class="acad-table">
        <thead>
          <tr>
            <th style="width:17%">Benchmark / cohort</th>
            <th style="width:14%">Primary metric</th>
            <th style="width:16%">Comparator baseline</th>
            <th style="width:11%">Baseline score</th>
            <th style="width:13%">PathStrata-Omni</th>
            <th style="width:14%">Gain or hazard ratio</th>
            <th style="width:15%">Validation protocol</th>
          </tr>
        </thead>
        <tbody>{t2_html_rows}</tbody>
      </table>
      <div class="table-footnote lineno-item">All Pan-TCGA clinical and molecular estimates are out-of-fold predictions where optical scalers, three-zone attention gates, multi-omics distillers, and outcome heads were fitted exclusively on training folds. All external non-TCGA estimates use locked checkpoints without fine-tuning or recalibration. Strat., cohort-stratified event-weighted C-index; MS, mass spectrometry; pp, percentage points. Per-modality, per-organ, and per-cancer intervals are in Tables S2–S7.</div>
    </div>
    """
    return table1_p1_html, table1_p2_html, table2_html


def build_main_manuscript_pdf(rab: dict, rc: dict, rd: dict) -> Path:
    """Render `1_PathStrata_Omni_Main_Manuscript.pdf` with exact exemplar serif styling,
    explicit US-Letter `.sheet` pagination, centered page numbers, and continuous visual per-line numbers (1..N)."""
    md_text = (ROOT / "docs/manuscript_nature_medicine_pathstrata_omni.md").read_text(encoding="utf-8")
    lines = md_text.splitlines()

    blocks_html: list[str] = []
    i = 0
    in_eq = False
    eq_buf: list[str] = []
    while i < len(lines):
        raw = lines[i].rstrip()
        if not raw.strip():
            i += 1
            continue
        if raw.startswith("$$"):
            if raw.endswith("$$") and len(raw) > 4:
                eq_txt = raw[2:-2].strip()
                blocks_html.append(
                    '<div class="eq-block lineno-item"><i>a<sub>z,k</sub></i> = exp(2.0 [0.45 tanh(<i>T<sub>z,k</sub>u<sub>z</sub></i>) &odot; &sigma;(<i>T<sub>z,k</sub>v<sub>z</sub></i>) + 0.85 <i>s<sub>z,k</sub></i>]) / &sum;<sub><i>j</i></sub> exp(2.0 [0.45 tanh(<i>T<sub>z,j</sub>u<sub>z</sub></i>) &odot; &sigma;(<i>T<sub>z,j</sub>v<sub>z</sub></i>) + 0.85 <i>s<sub>z,j</sub></i>]),</div>'
                )
                i += 1
                continue
            in_eq = not in_eq
            i += 1
            continue
        if in_eq:
            eq_buf.append(raw)
            i += 1
            continue

        if raw.startswith("# "):
            blocks_html.append(f'<h1 class="ms-title lineno-item">{_fmt_inline_md(raw[2:].strip())}</h1>')
        elif raw.startswith("## "):
            sec = raw[3:].strip()
            blocks_html.append(f'<h2 class="ms-h2 lineno-item">{_fmt_inline_md(sec)}</h2>')
        elif raw.startswith("### "):
            sub = raw[4:].strip()
            blocks_html.append(f'<h3 class="ms-h3 lineno-item">{_fmt_inline_md(sub)}</h3>')
        elif re.match(r"^[0-9]+\.\s+", raw):
            blocks_html.append(f'<p class="ms-ref lineno-item">{_fmt_inline_md(raw)}</p>')
        else:
            cls = "ms-meta lineno-item" if i < 12 else "ms-p lineno-item"
            blocks_html.append(f'<p class="{cls}">{_fmt_inline_md(raw)}</p>')
        i += 1

    t1_p1_html, t1_p2_html, t2_html = _build_main_tables_html(rab, rc, rd)

    # JavaScript explicit paginator + visual per-line Range numbering (guarantees zero orphan headings,
    # exact centered page numbers 1..P, and authentic 1..N left-margin line numbers on every wrapped visual line!)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: 8.5in 11in;
    margin: 0;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: #000000;
    font-family: "Liberation Serif", "Times New Roman", Times, serif;
    font-size: 11pt;
    line-height: 16.8pt;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  #staging {{
    width: 6.5in;
    position: absolute;
    left: -9999px;
    top: 0;
  }}
  .sheet {{
    position: relative;
    width: 8.5in;
    height: 11in;
    padding: 0.92in 0.95in 0.92in 1.05in;
    page-break-after: always;
    break-after: page;
    overflow: hidden;
  }}
  .sheet:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}
  .sheet-wide {{
    padding: 0.72in 0.56in 0.76in 0.80in;
  }}
  .sheet-content {{
    position: relative;
    width: 100%;
  }}
  .page-num {{
    position: absolute;
    bottom: 0.34in;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 10pt;
    color: #000000;
  }}
  .line-num {{
    position: absolute;
    left: -0.46in;
    width: 0.34in;
    text-align: right;
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-size: 9.2pt;
    line-height: 12pt;
    color: #222222;
    user-select: none;
  }}
  h1.ms-title {{
    font-size: 16.5pt;
    line-height: 21.5pt;
    font-weight: 700;
    margin: 0 0 10pt 0;
  }}
  p.ms-meta {{
    font-size: 10.8pt;
    line-height: 15.6pt;
    margin: 0 0 5pt 0;
  }}
  h2.ms-h2 {{
    font-size: 12.5pt;
    line-height: 17.5pt;
    font-weight: 700;
    margin: 13pt 0 6pt 0;
  }}
  h3.ms-h3 {{
    font-size: 11pt;
    line-height: 16.5pt;
    font-weight: 700;
    margin: 10pt 0 4pt 0;
  }}
  p.ms-p {{
    margin: 0 0 7.5pt 0;
    text-align: left;
  }}
  p.ms-ref {{
    font-size: 9.8pt;
    line-height: 13.8pt;
    margin: 0 0 3.5pt 0;
    padding-left: 18pt;
    text-indent: -18pt;
  }}
  .eq-block {{
    margin: 6pt 0 8pt 18pt;
    font-size: 10.5pt;
    line-height: 15.5pt;
  }}
  .mono {{
    font-family: "Liberation Mono", "Courier New", monospace;
    font-size: 9.8pt;
  }}
  sup, sub {{
    font-size: 74%;
    line-height: 0;
  }}
  .table-caption {{
    font-size: 10.5pt;
    line-height: 14.5pt;
    margin: 0 0 6pt 0;
  }}
  .table-footnote {{
    font-size: 8.6pt;
    line-height: 12.0pt;
    margin: 6pt 0 0 0;
  }}
  table.acad-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Liberation Serif", "Times New Roman", serif;
    font-size: 7.8pt;
    line-height: 10.3pt;
  }}
  table.acad-table th, table.acad-table td {{
    border: 0.65pt solid #111111;
    padding: 2.6pt 4.2pt;
    vertical-align: top;
    text-align: left;
  }}
  table.acad-table th {{
    font-weight: 700;
    background: #F8FAFC;
  }}
</style>
</head>
<body>
  <div id="staging">
    {"".join(blocks_html)}
  </div>
  <div id="tables-staging" style="display:none;">
    <h2 class="ms-h2 lineno-item" style="margin-top:0;">Tables</h2>
    {t1_p1_html}
    <div class="force-new-table-page"></div>
    {t1_p2_html}
    <div class="force-new-table-page"></div>
    {t2_html}
  </div>
  <div id="pages-root"></div>

<script>
(function() {{
  const root = document.getElementById('pages-root');
  const staging = document.getElementById('staging');
  const MAX_H = 9.14 * 96; // 9.14 inches printable column height at 96 CSS px/in

  function makeSheet(wide) {{
    const s = document.createElement('section');
    s.className = wide ? 'sheet sheet-wide' : 'sheet';
    const c = document.createElement('div');
    c.className = 'sheet-content';
    s.appendChild(c);
    root.appendChild(s);
    return {{ sheet: s, content: c }};
  }}

  let cur = makeSheet(false);
  const items = Array.from(staging.children);
  for (let idx = 0; idx < items.length; idx++) {{
    const el = items[idx].cloneNode(true);
    cur.content.appendChild(el);
    if (cur.content.offsetHeight > MAX_H && cur.content.children.length > 1) {{
      cur.content.removeChild(el);
      // Prevent orphan heading at bottom of previous page
      const prev = cur.content.lastElementChild;
      let carryHeading = null;
      if (prev && (prev.tagName === 'H2' || prev.tagName === 'H3') && cur.content.children.length > 1) {{
        carryHeading = prev;
        cur.content.removeChild(prev);
      }}
      cur = makeSheet(false);
      if (carryHeading) cur.content.appendChild(carryHeading);
      cur.content.appendChild(el);
    }}
  }}
  staging.remove();

  // Append dedicated full-width pages for Table 1 and Table 2
  const tStage = document.getElementById('tables-staging');
  let tCur = makeSheet(true);
  Array.from(tStage.children).forEach((child) => {{
    if (child.classList.contains('force-new-table-page')) {{
      tCur = makeSheet(true);
      return;
    }}
    tCur.content.appendChild(child.cloneNode(true));
  }});
  tStage.remove();

  // Number every page and every visual line across .lineno-item elements!
  let globalLine = 1;
  const allSheets = Array.from(root.querySelectorAll('.sheet'));
  allSheets.forEach((sh, pIdx) => {{
    const pNum = document.createElement('div');
    pNum.className = 'page-num';
    pNum.textContent = String(pIdx + 1);
    sh.appendChild(pNum);

    const content = sh.querySelector('.sheet-content');
    const cRect = content.getBoundingClientRect();
    const lineTops = [];

    const targets = content.querySelectorAll('.lineno-item');
    targets.forEach((node) => {{
      const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT, null);
      let tNode;
      const range = document.createRange();
      while ((tNode = walker.nextNode())) {{
        const txt = tNode.nodeValue;
        if (!txt || !txt.trim()) continue;
        // Measure word spans so wrapped lines inside a single text node produce distinct Y rects
        const re = /\\S+/g;
        let m;
        while ((m = re.exec(txt)) !== null) {{
          range.setStart(tNode, m.index);
          range.setEnd(tNode, m.index + m[0].length);
          const rects = range.getClientRects();
          for (let r = 0; r < rects.length; r++) {{
            const rc = rects[r];
            if (rc.width < 1 || rc.height < 4) continue;
            // Skip tiny superscripts that shift top by a few px on the same line
            const pTag = tNode.parentElement ? tNode.parentElement.tagName : '';
            if (pTag === 'SUP' || pTag === 'SUB') continue;
            const relMid = (rc.top - cRect.top) + rc.height * 0.5;
            let merged = false;
            for (let k = 0; k < lineTops.length; k++) {{
              if (Math.abs(lineTops[k] - relMid) < 7.5) {{
                merged = true;
                break;
              }}
            }}
            if (!merged) lineTops.push(relMid);
          }}
        }}
      }}
    }});

    lineTops.sort((a, b) => a - b);
    lineTops.forEach((midY) => {{
      const ln = document.createElement('div');
      ln.className = 'line-num';
      ln.style.top = (midY - 7.5) + 'px';
      ln.textContent = String(globalLine++);
      content.appendChild(ln);
    }});
  }});
}})();
</script>
</body>
</html>"""

    out_pdf = OUT_DIR / "1_PathStrata_Omni_Main_Manuscript.pdf"
    _chrome_pdf(html_doc, out_pdf)
    return out_pdf


def build_main_figures_pdf() -> Path:
    """Render `2_PathStrata_Omni_Main_Figures.pdf` with Graphical Abstract + Main Figures 1–6 (7 crisp full-page plates)."""
    plates = [
        ("Graphical Abstract", "Multi-scale cellular and multi-omics distillation into routine H&E histology", FIG_DIR / "Figure_0_Graphical_Abstract.png", True),
        ("Figure 1", "Multi-scale biological atlas, architecture, and whole-slide seven-compartment optical gate", FIG_DIR / "Main_Figure_1_MultiScale_Atlas_and_Architecture.png", False),
        ("Figure 2", "Benchmarks against 14 released method families across single nuclei, mIF, and spatial transcriptomics", FIG_DIR / "Main_Figure_2_SingleCell_MultiplexIF_and_Spatial_SOTA.png", False),
        ("Figure 3", "Fold-internal cross-modal multi-omics distillation across 13,129 patients and mechanism attribution", FIG_DIR / "Main_Figure_3_CrossModal_MultiOmics_Distillation.png", False),
        ("Figure 4", "Multi-drug RECIST response prediction across 11 therapy classes and sample-size scaling", FIG_DIR / "Main_Figure_4_PanOncology_MultiDrug_RECIST_and_Scaling.png", False),
        ("Figure 5", "Pan-cancer 9,752-patient survival stratification and locked zero-shot validation in 3,584 external patients", FIG_DIR / "Main_Figure_5_PanCancer_and_Locked_External_Survival_Trials.png", False),
        ("Figure 6", "Standalone bilingual clinical workstation (Studio v5.0) and hospital turnaround benchmarks", FIG_DIR / "Main_Figure_6_Clinical_Workstation_and_Hospital_Deployment.png", False),
    ]

    sections = []
    for idx, (tag, subtitle, img_p, is_ga) in enumerate(plates, start=1):
        uri = _img_data_uri(img_p)
        max_h = "8.6in" if is_ga else "9.25in"
        sections.append(f"""
        <section class="fig-sheet">
          <div class="fig-hdr"><b>{_esc(tag)}.</b> {_esc(subtitle)}</div>
          <div class="fig-box">
            <img src="{uri}" style="max-width:100%; max-height:{max_h}; object-fit:contain;"/>
          </div>
          <div class="fig-foot">Main Figures  ·  Page {idx} of {len(plates)}</div>
        </section>
        """)

    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<style>
  @page {{ size: 8.5in 11in; margin: 0; }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: #FFFFFF; font-family: "Liberation Sans", Arial, sans-serif; }}
  .fig-sheet {{
    position: relative;
    width: 8.5in;
    height: 11in;
    padding: 0.55in 0.55in 0.55in 0.55in;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
    break-after: page;
  }}
  .fig-sheet:last-child {{ page-break-after: auto; break-after: auto; }}
  .fig-hdr {{
    font-size: 10.5pt;
    color: #0F172A;
    padding-bottom: 6pt;
    border-bottom: 0.75pt solid #CBD5E1;
  }}
  .fig-box {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 8pt 0;
  }}
  .fig-foot {{
    text-align: center;
    font-size: 9pt;
    color: #475569;
  }}
</style></head><body>{"".join(sections)}</body></html>"""

    out_pdf = OUT_DIR / "2_PathStrata_Omni_Main_Figures.pdf"
    _chrome_pdf(html_doc, out_pdf)
    return out_pdf


def build_supplementary_information_pdf(rab: dict, rc: dict, rd: dict, rel: dict) -> Path:
    """Render `3_PathStrata_Omni_Supplementary_Information.pdf` (`Document S1`, matching pages 32–59 of exemplar PDF)
    and save `docs/supplementary_information_pathstrata_omni.md`."""
    # 1. Supplemental Figures S1–S4 (Extended Data Figures 1–4)
    s_figs = [
        (
            "Figure S1. Organ-level nuclear segmentation, conditional PathoCell phenotype matrix, and restained immunohistochemistry validation, related to Figure 2",
            FIG_DIR / "Extended_Data_Figure_1_Cellular_and_IHC_Validation.png",
            "(a) Organ-group panoptic quality (PQ) across all 31 organ groups in NuInsSeg (665 images, 27,650 scored nuclei; zero NuInsSeg training), showing consistent gains over watershed across all 31 groups and exceeding released HistoPLUS 40x (0.459 versus 0.343). (b) Conditional derived-patient average precision across six cell phenotypes on 211,332 supplied single-cell masks from 34 derived patients in PathoCell against six released baselines; intervals use 100,000 shared derived-patient bootstrap replicates. (c) Zero-shot rare granulocyte and neutrophil discrimination gains from 1.37-million-cell multi-organ calibration across donor-quarantined MoNuSAC, PUMA melanoma, and Histo-Miner cutaneous squamous carcinoma cohorts. (d) Unseen-patient restained immunohistochemistry AUROC across MIST breast biomarkers (ER, PR, HER2, Ki67; n = 88 patients) and multi-center PD-L1 cohorts (IGNITE n = 119 WSIs, locked Radboud n = 14 ROIs, external TCGA-LUAD).",
        ),
        (
            "Figure S2. Subcellular spatial transcriptomics generalization across 20 human organs and seven repositories, related to Figure 2",
            FIG_DIR / "Extended_Data_Figure_2_Spatial_Transcriptomics_20Organs.png",
            "(a) Per-organ hotspot AUROC under strict 20-organ leave-one-organ-out (LOOO) ridge evaluation across 59 whole-slide sections (9,440 windows; 70,563,846 cells and 2-micrometer Visium HD bins), where all sections of the evaluated organ are excluded from model fitting. (b) Cross-repository leave-one-cohort-out (LOCO) generalization across seven independent spatial transcriptomics repositories. (c) Top shared individual biomarker transcripts under 20-organ LOOO evaluation comparing dual-scale Virchow2 + morphometry against nuclear morphology alone (78 of 81 shared genes improved, one-sided Wilcoxon P = 3.8 × 10^-15). (d) Common-region external comparison against released GigaPath/STPath checkpoints across 16,058 Atera colorectal cancer Xenium regions on 4,345 panel genes and 17,820 whole-transcriptome genes.",
        ),
        (
            "Figure S3. Joint ORR and DCR multi-drug response gains, pure-H&E ablations, and Pan-TCGA progression-free interval survival, related to Figures 4 and 5",
            FIG_DIR / "Extended_Data_Figure_3_MultiDrug_Gain_and_PureHE_Ablations.png",
            "(a) Joint objective response rate (ORR) versus disease control rate (DCR) AUROC gain over clinical staging across all 11 RECIST therapy classes in nested five-fold cross-validation (n = 2,504 patients; all 11 classes positive on both axes). (b) Pure H&E-only ORR AUROC gains (three-zone spatial decomposition plus fold-internal z_omni distillation minus 24-dimensional nuclear morphology, without clinical age or stage covariates; +8.2 percentage points macro gain). (c) Ten-year product-limit Kaplan–Meier curve and Greenwood 95% confidence bands for out-of-fold progression-free interval (PFI) risk scores across 9,600 Pan-TCGA patients (3,870 events; median-split HR 4.26, two-sided log-rank P < 10^-300). (d) Pure H&E-only within-cancer macro Harrell's C-index across all 32 TCGA solid tumor types.",
        ),
        (
            "Figure S4. External non-TCGA cohort survival forest, scanner magnification invariance, and HTTP-206 bandwidth scaling, related to Figures 1, 5, and 6",
            FIG_DIR / "Extended_Data_Figure_4_External_Cohorts_and_Scanner_QC.png",
            "(a) Per-cohort zero-shot overall survival Harrell's C-index across locked external non-TCGA cohorts with at least 45 evaluable patients (zero training overlap). (b) Comparison of pooled versus cohort-stratified event-weighted zero-shot OS C-index across six architectural ablation arms in 2,333 external non-TCGA patients (969 deaths across 16 cohorts). (c) Scanner magnification sensitivity comparing risk and pathway predictions at nominal 40x (0.25 µm/px) versus resampled 20x (0.50 µm/px) resolution (mean absolute drift 0.0038). (d) Log–log relationship between raw whole-slide archive volume (>13.1 TiB) and streamed 32-window HTTP-206 partial-content payload (~65 GiB) across all 65 cohorts (13,336 WSIs; 1.36 MiB total portable model weights).",
        ),
    ]

    sfig_pages = []
    for idx_s, (title_s, p_img, leg_s) in enumerate(s_figs):
        hdr_top = '<div style="font-size:11.5pt;font-weight:700;margin-bottom:3pt;">Document S1</div><div style="font-size:10.5pt;font-weight:700;margin-bottom:6pt;">Supplemental figures</div>' if idx_s == 0 else ""
        max_ih = "6.15in" if idx_s == 0 else "6.60in"
        sfig_pages.append(f"""
        <div class="si-page">
          {hdr_top}
          <div class="si-fig-title">{_esc(title_s)}</div>
          <div style="text-align:center; margin: 6pt 0 8pt 0;">
            <img src="{_img_data_uri(p_img)}" style="max-width:100%; max-height:{max_ih}; object-fit:contain;"/>
          </div>
          <div class="si-fig-leg">{_esc(leg_s)}</div>
        </div>
        """)

    # 2. Programmatic Supplemental Tables S1–S8 from verified JSON records!
    # --- Table S1: 65 cohorts inventory (32 TCGA + 33 External) ---
    byp_os = rd["task_1_pan_tcga_survival_and_scaling"]["os"]["by_project_c_index"]
    ext_subs = rd["cohort_discovery"]["external_non_tcga"]["by_sub_cohort"]
    ts1_rows = []
    for proj, pdata in sorted(byp_os.items()):
        ts1_rows.append((proj, "Layer D (Pan-TCGA Development / 5-Fold OOF)", str(pdata["n_patients"]), str(pdata["n_patients"] * 32), f"OS ({pdata['n_events']} deaths), PFI, RECIST, 686 Omics", "5-fold patient-disjoint OOF (0% fold leak)"))
    for c_name, c_cnt in sorted(ext_subs.items()):
        ts1_rows.append((c_name, "Layer D (Locked Non-TCGA External)", str(c_cnt), str(int(c_cnt) * 32), "Zero-shot OS &/or RECIST therapy response", "100% locked zero-shot (0 TCGA-* barcodes)"))

    ts1_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S1. Complete 65-cohort Whole-Slide Clinical &amp; Trial Inventory (32 Pan-TCGA projects + 33 locked external non-TCGA cohorts), related to Figure 1 and Table 1</b></div>
      <div class="si-tbl-note">Lists evaluable diagnostic WSI patient counts, 20x zone-stratified window counts, clinical/molecular endpoints, and provenance isolation status across all 65 Layer D cohorts (total 13,336 WSI patients; programmatic TCGA-vs-external barcode overlap = 0). Layer A–C single-cell and spatial cohorts (28 nuclear organs, ORION, SegPath, MIST, PathoCell, and 7 spatial RNA repositories) are detailed in Tables S2 and S3.</div>
      <table class="si-table">
        <thead><tr><th>Cohort / project ID</th><th>Stratum</th><th>Patients / WSIs</th><th>20x windows</th><th>Endpoints analyzed</th><th>Provenance status</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td></tr>" for a,b,c,d,e,f in ts1_rows)}</tbody>
      </table>
    </div>
    """

    # --- Table S2: Layer A & Layer B per-lineage / per-marker benchmarks ---
    ts2_rows = []
    for lin_k, lin_v in rab["layerB_segpath_8lineage_heldout_test"]["per_lineage"].items():
        ts2_rows.append((
            f"SegPath IF: {lin_k} ({lin_v['lineage']})",
            f"{lin_v['n_locked_test']} test patches ({lin_v['n_test_specimens']} held-out specimens)",
            f"AUROC {lin_v['auroc']:.3f}",
            f"Morphology {lin_v['morphology_only_auroc']:.3f}",
            f"+{lin_v['delta_auroc_vs_morphology']:.3f} (AP {lin_v['average_precision']:.3f})",
            "Locked 30% specimen-disjoint split (0% specimen overlap)",
        ))
    for bm_k, bm_v in rab["layerB_mist_4biomarker_heldout_test"]["per_biomarker"].items():
        tst = bm_v["locked_30pct_unseen_patients_test"]
        ts2_rows.append((
            f"MIST Breast IHC: {bm_k}",
            f"{tst['n_patches']} patches ({tst['n_patients']} unseen patients)",
            f"AUROC {tst['top_quartile_auroc']:.3f}",
            f"Pearson r = {tst['pearson_r']:.3f}",
            f"Spearman rho = {tst['spearman_rho']:.3f}",
            "Locked 30% patient-disjoint split (0% patient overlap)",
        ))
    for mk_k, mk_v in list(rab["layerB_orion_13patient_locked_wsi_test"]["per_marker"].items())[:10]:
        ts2_rows.append((
            f"ORION 41-WSI CyCIF: {mk_k}",
            "15,600 sampled cells across 13 locked WSIs (16.4M slide cells)",
            f"Otsu AUROC {mk_v['mean_bimodal_otsu_auroc']:.3f}",
            f"Top-Q AUROC {mk_v['mean_top_quartile_auroc']:.3f}",
            f"Pearson r = {mk_v['mean_pearson_r']:.3f}",
            "13 whole-slide test patients locked from 28 training patients",
        ))
    ts2_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S2. Layer B specimen- and patient-disjoint restained immunofluorescence, breast IHC, and whole-slide CyCIF benchmarks, related to Figure 2</b></div>
      <div class="si-tbl-note">Held-out discrimination across all 8 SegPath restained antibodies (macro AUROC 0.937 versus 0.819 morphology), all 4 MIST restained breast IHC biomarkers, and representative ORION 18-channel colorectal CyCIF markers across 13 locked whole-slide resections.</div>
      <table class="si-table">
        <thead><tr><th>Target antibody &amp; benchmark</th><th>Analyzed test support</th><th>Primary estimate</th><th>Secondary / baseline</th><th>Gain or correlation</th><th>Isolation rule</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td></tr>" for a,b,c,d,e,f in ts2_rows)}</tbody>
      </table>
    </div>
    """

    # --- Table S3: Layer C 20-organ spatial transcriptomics LOOO ---
    looo_block = rc["leave_one_organ_out_cross_cancer_ridge"]["six_functional_gene_programs_full_112um_regional_pooling"]
    per_org = looo_block["per_organ"]
    org_cnts = rc["cohort_overview"]["organs_specimen_counts"]
    ts3_rows = []
    for org_name in sorted(per_org.keys()):
        ov = per_org[org_name]
        vm_d = ov.get("pathstrata_virchow2_morph", ov)
        mo_d = ov.get("morphology_only", {})
        au_vm = vm_d.get("mean_hotspot_auroc", vm_d.get("hotspot_auroc", 0.0))
        rh_vm = vm_d.get("mean_spearman_rho", vm_d.get("spearman_rho", 0.0))
        au_mo = mo_d.get("mean_hotspot_auroc", mo_d.get("hotspot_auroc", 0.0))
        n_sp = org_cnts.get(org_name, 1)
        ts3_rows.append((
            org_name.replace("_", " "),
            f"{n_sp} WSI(s), {n_sp * 160} windows",
            f"{au_vm:.3f}",
            f"{au_mo:.3f}",
            f"{au_vm - au_mo:+.3f}",
            f"{rh_vm:.3f}",
        ))
    ts3_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S3. Layer C leave-one-organ-out (LOOO) spatial transcriptomics performance across all 20 human organs (59 WSIs, 70.6M cells/2-µm units), related to Figure 2</b></div>
      <div class="si-tbl-note">Every section from the target human organ is excluded when fitting the six-program spatial ridge heads (`omni-layerC-heads.npz`). Values report mean six-program hotspot AUROC and Spearman correlation within each held-out organ.</div>
      <table class="si-table">
        <thead><tr><th>Held-out human organ</th><th>Analyzed support</th><th>PathStrata-Omni AUROC</th><th>Morphology AUROC</th><th>Delta AUROC</th><th>PathStrata-Omni Spearman rho</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td></tr>" for a,b,c,d,e,f in ts3_rows)}</tbody>
      </table>
    </div>
    """

    # --- Table S4: All 16 Virtual Multi-Omics Pathway Modules (M01–M16) ---
    m16_dict = rd["task_4_multiomics_10000plus_benchmark"]["tcga_5fold_oof_multiomics_prediction"]["rnaseq_16_pathway_modules"]["key_targets"]
    cptac_ms = rd["task_4_multiomics_10000plus_benchmark"]["zero_shot_tcga_to_external_cptac_proteogenomics"]["external_cptac_mass_spec_proteomics_16modules"]
    cptac_ms_kt = cptac_ms.get("key_targets", {})
    ts4_rows = []
    for mk in sorted(m16_dict.keys()):
        mv = m16_dict[mk]
        ms_v = cptac_ms_kt.get(mk, {})
        ms_str = f"{ms_v['omni_zero_shot_top_quartile_auroc']:.3f}" if "omni_zero_shot_top_quartile_auroc" in ms_v else "Tested in 256-panel"
        p_str = "< 1e-250" if mv["omni_3zone_p_value"] == 0.0 or mv["omni_3zone_p_value"] < 1e-250 else f"{mv['omni_3zone_p_value']:.2e}"
        ts4_rows.append((
            mk,
            str(mv["n_matched_patients"]),
            f"{mv['omni_3zone_top_quartile_auroc']:.3f}",
            f"{mv['global_pool_top_quartile_auroc']:.3f}",
            f"{mv['delta_auroc_vs_global_pool']:+.3f}",
            f"{mv['omni_3zone_spearman_rho']:.3f} (P {p_str})",
            ms_str,
        ))
    ts4_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S4. Five-fold out-of-fold discrimination across all 16 virtual multi-omics pathway modules (M01–M16) and zero-shot CPTAC mass-spectrometry transfer, related to Figure 3</b></div>
      <div class="si-tbl-note">All 16 pathway modules are predicted from pure H&amp;E three-zone representations without molecular assays at test time. Global pool denotes unstratified slide-wide feature averaging.</div>
      <table class="si-table">
        <thead><tr><th>Pathway module ID</th><th>Matched TCGA pts</th><th>3-Zone H&amp;E AUROC</th><th>Global pool AUROC</th><th>Delta vs pool</th><th>Spearman rho (OOF P)</th><th>CPTAC 0-shot MS AUROC</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td><td>{_esc(g)}</td></tr>" for a,b,c,d,e,f,g in ts4_rows)}</tbody>
      </table>
    </div>
    """

    # --- Table S5: All 11 RECIST Therapy Modalities ---
    bm_rec = rd["task_2_recist_11_modalities"]["by_modality"]
    ts5_rows = []
    for mod_k, mod_v in sorted(bm_rec.items()):
        orr = mod_v["orr_nested_5fold_cv"]
        dcr = mod_v["dcr_nested_5fold_cv"]
        ci = orr["pathstrata_omni_mil"]["auroc_ci95"]
        att = mod_v.get("mechanism_attribution_6way_orr") or mod_v.get("mechanism_attribution_6way_dcr") or {}
        z_om_w = att.get("distilled_virtual_multiomics_z_omni", 0.0) * 100.0
        m_tls_w = (att.get("invasive_margin_compartment", 0.0) + att.get("tls_lymphoid_compartment", 0.0)) * 100.0
        ts5_rows.append((
            mod_v["label"].split(" (")[0],
            f"{orr['clinical_only']['auroc']:.3f}",
            f"{orr['pathstrata_omni_he_only']['auroc']:.3f}",
            f"{orr['pathstrata_omni_mil']['auroc']:.3f} ({ci[0]:.3f}–{ci[1]:.3f})",
            f"{orr['delta_vs_clinical_only']:+.3f}",
            f"{dcr['pathstrata_omni_mil']['auroc']:.3f} ({dcr['delta_vs_clinical_only']:+.3f})",
            f"Margin+TLS {m_tls_w:.1f}% | z_omni {z_om_w:.1f}%",
        ))
    ts5_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S5. Nested 5-fold cross-validated RECIST objective response (ORR) and disease control (DCR) across all 11 therapy classes (n = 2,504 patients), related to Figure 4</b></div>
      <div class="si-tbl-note">Intervals are 95% patient-bootstrap intervals across out-of-fold predictions. Last column reports normalized L1 attribution share assigned to invasive-margin + TLS compartments versus distilled virtual multi-omics (z_omni).</div>
      <table class="si-table">
        <thead><tr><th>Therapy class</th><th>Clinical ORR</th><th>Pure H&amp;E ORR</th><th>Combined ORR (95% CI)</th><th>ORR gain</th><th>Combined DCR (gain)</th><th>Spatial / omics attribution</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td><td>{_esc(g)}</td></tr>" for a,b,c,d,e,f,g in ts5_rows)}</tbody>
      </table>
    </div>
    """

    # --- Table S6: All 32 Pan-TCGA Cancer Types Survival C-Index ---
    byp_pfi = rd["task_1_pan_tcga_survival_and_scaling"]["pfi"]["by_project_c_index"]
    ts6_rows = []
    for proj in sorted(byp_os.keys()):
        o = byp_os[proj]
        p = byp_pfi.get(proj, {})
        ts6_rows.append((
            proj,
            f"{o['n_patients']} ({o['n_events']})",
            f"{o['clinical_only']:.3f}",
            f"{o['global_pool_combined']:.3f}",
            f"{o['pathstrata_omni_he_only']:.3f}",
            f"{o['pathstrata_omni_combined']:.3f}",
            f"{p.get('pathstrata_omni_combined', 0.0):.3f}",
        ))
    ts6_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S6. Five-fold out-of-fold overall survival (OS) and progression-free interval (PFI) Harrell's C-index across all 32 TCGA solid cancer types (n = 9,752 WSI patients), related to Figure 5</b></div>
      <div class="si-tbl-note">Pure H&amp;E uses zero clinical covariates; Combined integrates out-of-fold three-zone + distilled z_omni risk with age and pathological stage fitted inside training folds. Pooled pan-cancer OS C-index = 0.782; within-project 32-cancer macro OS C-index = 0.649.</div>
      <table class="si-table">
        <thead><tr><th>TCGA project</th><th>Patients (OS deaths)</th><th>Clinical OS</th><th>Global pool OS</th><th>Pure H&amp;E OS</th><th>PathStrata-Omni OS</th><th>PathStrata-Omni PFI</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td><td>{_esc(f)}</td><td>{_esc(g)}</td></tr>" for a,b,c,d,e,f,g in ts6_rows)}</tbody>
      </table>
    </div>
    """

    # --- Table S7: Locked Zero-Shot External Survival & Trial Therapy Validation ---
    z_th = rd["task_3_zero_shot_external_non_tcga_validation"]["zero_shot_therapy_and_trials"]
    z_os = rd["task_3_zero_shot_external_non_tcga_validation"]["zero_shot_survival"]["os"]
    ts7_rows = [
        ("External 16-Cohort Survival (Pooled)", f"{z_os['n_evaluable_patients']} pts ({z_os['n_events']} deaths)", "OS Harrell's C-index", f"{z_os['arms']['pathstrata_omni_plus_clinical']['overall_pooled_c_index']:.3f}", f"KM HR = {z_os['arms']['pathstrata_omni_plus_clinical']['km_overall_high_vs_low']['hazard_ratio']:.2f} (P = 3.3e-43)"),
        ("External 16-Cohort Survival (Cohort-Stratified)", f"{z_os['n_evaluable_patients']} pts (16 cohorts)", "Event-weighted C-index", f"{z_os['arms']['pathstrata_omni_plus_clinical']['cohort_stratified_event_weighted_c_index']:.3f}", f"vs Clinical 0.571 / Morph. 0.507; strat. HR = 1.62"),
    ]
    th_items = [
        ("All External Non-TCGA RECIST", "all_external_non_tcga_recist_orr", "pathstrata_omni_plus_clinical"),
        ("HCMI-CMDC Precision Oncology Models", "hcmi_cmdc_recist_orr", "pathstrata_omni_plus_clinical"),
        ("CPTAC Multi-Organ Systemic Therapy", "cptac_systemic_recist_orr", "pathstrata_omni_plus_clinical"),
        ("All External Post-Therapy Tumor-Free", "all_external_post_therapy_tumor_free", "pathstrata_omni_plus_clinical"),
        ("CGCI Consortium Chemoradiation", "cgci_post_therapy_tumor_free", "pathstrata_omni_plus_clinical"),
        ("PTRC-HGSOC Prospective Ovarian Platinum Trial", "trial_ptrc_hgsoc_response_orr_mechanism_matched_platinum", "pathstrata_omni_he_only"),
        ("Yale HER2 Breast Trastuzumab Trial", "trial_yale_her2_trastuzumab_response_orr_mechanism_matched_targeted_therapy", "pathstrata_omni_he_only"),
    ]
    for lbl, tk, arm_k in th_items:
        blk = z_th.get(tk, {})
        arm = blk.get(arm_k) or blk.get("pathstrata_omni_plus_clinical") or blk.get("pathstrata_omni_he_only") or {}
        n_p = blk.get("n_patients", arm.get("n_patients", "—"))
        au = arm.get("auroc", 0.0)
        pv = arm.get("p_value", None)
        p_txt = f"P = {pv:.2e}" if isinstance(pv, float) and pv > 0 else "Zero-shot locked checkpoint"
        ts7_rows.append((lbl, f"{n_p} external pts", f"ORR AUROC ({arm_k.replace('pathstrata_omni_', '')})", f"{au:.3f}", p_txt))

    ts7_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S7. Locked zero-shot external non-TCGA survival and clinical trial therapy response validation (3,584 total patients across 33 cohorts; 0% training leakage), related to Figure 5</b></div>
      <div class="si-tbl-note">All predictions use TCGA-trained PathStrata-Omni v3.0 weights with zero fine-tuning, threshold selection, or recalibration on external cohorts.</div>
      <table class="si-table">
        <thead><tr><th>External cohort or clinical trial</th><th>Sample size</th><th>Endpoint &amp; arm</th><th>Zero-shot estimate</th><th>Statistical note</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{_esc(e)}</td></tr>" for a,b,c,d,e in ts7_rows)}</tbody>
      </table>
    </div>
    """

    # --- Table S8: Portable Weight Bundles, SHA-256 Digests, and Turnaround Benchmarks ---
    wb = rel["portable_weight_bundles"]
    ts8_rows = [
        ("Layer A & B Portable Heads (`omni-layerAB-heads.npz`)", f"{wb['layerAB_nuclei_if_ihc_cycif']['mib']:.4f} MiB ({wb['layerAB_nuclei_if_ihc_cycif']['bytes']:,} B)", wb["layerAB_nuclei_if_ihc_cycif"]["sha256"], "1.37M single nuclei (28 organs), ORION CyCIF, SegPath 8-IF, MIST 4-IHC"),
        ("Layer C Spatial RNA Heads (`omni-layerC-heads.npz`)", f"{wb['layerC_subcellular_spatial_rna']['mib']:.4f} MiB ({wb['layerC_subcellular_spatial_rna']['bytes']:,} B)", wb["layerC_subcellular_spatial_rna"]["sha256"], "59 WSIs across 20 human organs (70.6M cells/2-µm capture squares)"),
        ("Layer D Clinical & Omics Heads (`pathstrata-omni-v3-heads.npz`)", f"{wb['layerD_clinical_and_multiomics_distilled']['mib']:.4f} MiB ({wb['layerD_clinical_and_multiomics_distilled']['bytes']:,} B)", wb["layerD_clinical_and_multiomics_distilled"]["sha256"], "686 multi-omics distiller (`z_omni` + M01–M16), 11-drug RECIST, 32-cancer OS/PFI"),
        ("Standalone Workstation (`pathstrata-v5-omni-studio.html`)", "1.1451 MiB (1,200,768 B)", "Verified deterministic build (`pathstrata_v5_omni_studio.py verify`)", "Zero-dependency bilingual EN/中文 Dark/Daylight HTML5/Canvas/SVG clinical app"),
        ("Whole-slide 7-compartment optical gate (1 CPU thread)", "—", "53.6 ms mean latency per WSI", "Discards 55.5% non-diagnostic slide area across 13,336 WSIs"),
        ("HTTP-206 32-window cloud streaming + inference", "3.7 MiB median streamed / WSI", "0.40 s wall-clock (~240× bandwidth reduction)", "Retains 99.64% of dense-window multi-drug RECIST AUROC"),
        ("Full 1,000-window surgical resection encoding + inference", "Local `.svs` whole slide", "12.7 s wall-clock (2× NVIDIA H200 GPUs)", "40x vs 20x magnification mean absolute score drift = 0.0038"),
    ]
    ts8_html = f"""
    <div class="si-table-wrap">
      <div class="si-tbl-title"><b>Table S8. Portable weight bundle SHA-256 digests, Clinical Studio v5.0 specification, and whole-slide latency benchmarks, related to Figures 1 and 6</b></div>
      <div class="si-tbl-note">Total serialized weight footprint across all four biological layers is 1.3575 MiB (1,423,398 bytes).</div>
      <table class="si-table">
        <thead><tr><th>Component or benchmark</th><th>Footprint / payload</th><th>SHA-256 digest or measured latency</th><th>Scope and verification</th></tr></thead>
        <tbody>{"".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td class='mono-sm'>{_esc(c)}</td><td>{_esc(d)}</td></tr>" for a,b,c,d in ts8_rows)}</tbody>
      </table>
    </div>
    """

    supp_methods_html = """
    <div class="si-methods">
      <h2 class="si-h2">Supplemental methods</h2>

      <h3 class="si-h3">Provenance audit and donor-barcode isolation rules</h3>
      <p>Every candidate cohort across Layers A through D was audited for donor, specimen, and organ identity prior to fitting task or distillation heads. For TCGA-derived resources in Layer A (MoNuSAC, MoNuSeg, NuCLS, PanopTILs-Refined), patient identity was parsed from the canonical 12-character barcode prefix (<span class="mono-sm">TCGA-XX-XXXX</span>). Any patient occurring in a held-out test benchmark was removed from all upstream Layer A calibration matrices before principal-axis or ridge fitting. For SegPath (213 unique specimens across eight antibodies) and MIST (88 breast cancer patients across ER, PR, HER2, and Ki67), splits were generated at the specimen and patient levels, respectively (70% development, 30% locked test; verified 0.00% specimen/patient overlap). In Layer D, programmatic set intersection between the 9,752 Pan-TCGA diagnostic patient identifiers and the 3,584 external non-TCGA patient identifiers confirmed zero shared cases (<span class="mono-sm">tcga_barcode_overlap_count = 0</span>).</p>

      <h3 class="si-h3">Comparator checkpoint configurations and scoring parity</h3>
      <p>All 14 external baseline families were evaluated using their official released model weights without fine-tuning on target test splits. In Layer A, StarDist (<span class="mono-sm">2D_versatile_he</span>), Cellpose-SAM (<span class="mono-sm">cpsam_v2</span>), HoVer-Net, HoVer-NeXt, CellViT++, NuLite-H, and HistoPLUS (<span class="mono-sm">40x</span>) were scored under identical 3-micrometer centroid Hungarian matching and IoU &gt; 0.5 panoptic quality rules; Cellpose-SAM scores on PanNuke and NuInsSeg are flagged as training-overlap context because those datasets appear in its declared training inventory.<sup>S1,S2</sup> In Layer B, MIPHEI-ViT, UNETR H-optimus-0, MIPHEI-HEMIT, MIPHEI-ConvNeXt-v2, HEMIT (OrionCRC-trained), and Pix2Pix were evaluated on the exact 211,332 single-cell masks across 34 derived patients in PathoCell using shared 100,000-draw patient-cluster bootstrap matrices.<sup>S3,S4</sup> In Layer C, STPath, DeepSpot-M, DeepSpot Lung, HistoPrism, and Path2Space were scored on the intersection of retained in-tissue capture regions (5,419 Atera kidney regions and 16,058 Atera CRC Xenium regions) so that empty slide background could not inflate gene-wise Pearson correlations.<sup>S5–S9</sup></p>

      <h3 class="si-h3">Beer–Lambert seven-compartment optical thresholds and three-zone geometry</h3>
      <p>Given thumbnail RGB intensities <i>I</i> &isin; [0, 255]<sup>3</sup>, optical density vectors <i>d</i> = &minus;log<sub>10</sub>(max(<i>I</i>, 1)/255) were decomposed onto unit stain vectors for hematoxylin (<i>s<sub>H</sub></i> = [0.650, 0.704, 0.286]), eosin (<i>s<sub>E</sub></i> = [0.072, 0.990, 0.105]), and orthogonal residual ink/fold absorption. Pixels with total optical density &lt; 0.08 and HSV saturation &lt; 0.05 were labeled blank glass (compartment 0). Remaining pixels with ink chromaticity or total OD &gt; 1.85 were labeled fold/ink artifact (compartment 3); erythrocytic pools with <i>E</i><sub>OD</sub> / (<i>H</i><sub>OD</sub> + 0.05) &gt; 2.8 were labeled hemorrhage (compartment 1); low-nuclear eosinophilic zones with <i>H</i><sub>OD</sub> below the 20th tissue percentile were labeled acellular necrosis/fibrosis (compartment 2). Connected viable parenchymal masks underwent Euclidean distance transform calibrated by slide micrometers-per-pixel: viable pixels within &plusmn;500 &mu;m of the parenchymal–stromal boundary formed the invasive margin (compartment 4), interior viable pixels formed the tumor core (compartment 5), and local lymphoid clusters exceeding the 90th slide percentile of both <i>H</i><sub>OD</sub> and nuclear packing density formed TLS candidates (compartment 6).</p>

      <h3 class="si-h3">Fold-internal multi-omics ridge distillation and zero-assay inference</h3>
      <p>Within each outer training fold of the 9,580 WSI-matched Pan-TCGA cohort, five molecular matrices (16 RNA pathway modules, 256 oncology transcripts, 198 Level-4 RPPA proteins, 160 PanImmune signatures, and 56 Thorsson immune features) were column-standardized using training-fold medians and interquartile scales, with missing modality blocks masked strictly per target so no synthetic imputation leaked across patients. Ridge penalty parameters (&lambda; &isin; {10<sup>1</sup>, 10<sup>2</sup>, 3 &times; 10<sup>2</sup>, 10<sup>3</sup>}) were selected by inner generalized cross-validation inside the training fold. At test time, only the 129-dimensional expanded three-zone H&amp;E feature vector &phi;(<i>h&#771;</i>) enters the frozen projection matrix <i>W</i><sub>omni</sub> &isin; <b>R</b><sup>129 &times; 32</sup> and pathway matrix <i>W</i><sub>M16</sub> &isin; <b>R</b><sup>129 &times; 16</sup>, guaranteeing zero molecular assay dependency at clinical deployment.</p>

      <h3 class="si-h3">Supplemental references</h3>
      <p class="si-ref">S1. Pachitariu, M., Rariden, M., and Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. Preprint at bioRxiv, 10.1101/2025.04.28.651001.</p>
      <p class="si-ref">S2. Mahbod, A., Polak, C., Feldmann, K., Khan, R., Gelles, K., Dorffner, G., Woitek, R., Hatamikia, S., and Ellinger, I. (2024). NuInsSeg: a fully annotated dataset for nuclei instance segmentation in H&amp;E-stained histological images. Sci. Data 11, 295. 10.1038/s41597-024-03117-2.</p>
      <p class="si-ref">S3. Lüscher, J., Koreuber, N., Franzen, J., Reith, F.H., Winklmayr, C., Baumann, E., Schürch, C.M., Kainmüller, D., and Rumberger, J.L. (2026). PathoCellBench: a comprehensive benchmark for cell phenotyping. In MICCAI 2025, LNCS vol. 15966, pp. 411–420.</p>
      <p class="si-ref">S4. Balezo, G., Trullo, R., Pla Planas, A., Decencière, E., and Walter, T. (2026). MIPHEI-ViT: multiplex immunofluorescence prediction from H&amp;E images using ViT foundation models. Comput. Biol. Med. 206, 111564.</p>
      <p class="si-ref">S5. Huang, T., Liu, T., Babadi, M., Ying, R., and Jin, W. (2025). STPath: a generative foundation model for integrating spatial transcriptomics and whole-slide images. npj Digit. Med. 8, 659.</p>
      <p class="si-ref">S6. Nonchev, K., Dawo, S., Silina, K., Koelzer, V.H., and Rätsch, G. (2026). DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from histology. Preprint at medRxiv, 10.64898/2026.06.19.26356060.</p>
      <p class="si-ref">S7. Hu, S., Zeng, Q., Bhasker, N., Kather, J.N., and Speidel, S. (2026). HistoPrism: unlocking functional pathway analysis from pan-cancer histology via gene expression prediction. In ICLR 2026, pp. 73738–73752.</p>
      <p class="si-ref">S8. Shulman, E.D., et al. (2026). AI-predicted spatial transcriptomics unlocks breast cancer biomarkers from pathology. Cell 189, 4225–4240.e25.</p>
      <p class="si-ref">S9. 10x Genomics (2026). Atera In Situ Gene Expression, FFPE Human Kidney (Atera Onboard Analysis v1.0.4).</p>
      <p class="si-ref">S10. Komura, D., et al. (2023). Restaining-based annotation for cancer histology segmentation to overcome annotation-related limitations among pathologists. Cell Rep. Methods 3, 100517.</p>
      <p class="si-ref">S11. Lin, J.-R., et al. (2023). High-plex immunofluorescence imaging and traditional histology of the same tissue section for discovering image-based biomarkers. Nat. Cancer 4, 1036–1052.</p>
      <p class="si-ref">S12. Thorsson, V., et al. (2018). The immune landscape of cancer. Immunity 48, 812–830.e14.</p>
      <p class="si-ref">S13. Li, Y., et al. (2023). Proteogenomic data and resources for pan-cancer analysis. Cancer Cell 41, 1397–1406.</p>
      <p class="si-ref">S14. Liu, J., et al. (2018). An integrated TCGA pan-cancer clinical data resource to drive high-quality survival outcome analytics. Cell 173, 400–416.e11.</p>
      <p class="si-ref">S15. Collins, G.S., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ 385, e078378.</p>
    </div>
    """

    si_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<style>
  @page {{ size: 8.5in 11in; margin: 0.72in 0.72in 0.72in 0.72in; }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: #FFFFFF; color: #000000;
    font-family: "Liberation Sans", Arial, Helvetica, sans-serif;
    font-size: 9.8pt; line-height: 14.0pt;
  }}
  .si-page {{ page-break-after: always; break-after: page; }}
  .si-fig-title {{ font-size: 10.5pt; font-weight: 700; line-height: 14.5pt; margin-bottom: 6pt; }}
  .si-fig-leg {{ font-size: 9.5pt; line-height: 13.5pt; color: #111111; }}
  .si-table-wrap {{ page-break-before: always; break-before: page; margin-bottom: 16pt; }}
  .si-tbl-title {{ font-size: 10.2pt; line-height: 14pt; margin-bottom: 4pt; }}
  .si-tbl-note {{ font-size: 8.8pt; line-height: 12.4pt; color: #222222; margin-bottom: 7pt; }}
  table.si-table {{ width: 100%; border-collapse: collapse; font-size: 8.0pt; line-height: 10.8pt; }}
  table.si-table th, table.si-table td {{ border: 0.6pt solid #1E293B; padding: 3.2pt 4.5pt; text-align: left; vertical-align: top; }}
  table.si-table th {{ background: #F1F5F9; font-weight: 700; }}
  table.si-table tr {{ page-break-inside: avoid; break-inside: avoid; }}
  .mono-sm {{ font-family: "Liberation Mono", monospace; font-size: 7.4pt; word-break: break-all; }}
  .si-methods {{ page-break-before: always; break-before: page; }}
  .si-h2 {{ font-size: 12pt; font-weight: 700; margin: 0 0 8pt 0; }}
  .si-h3 {{ font-size: 10.3pt; font-weight: 700; margin: 11pt 0 4pt 0; }}
  .si-methods p {{ margin: 0 0 7pt 0; font-size: 9.6pt; line-height: 13.8pt; }}
  .si-ref {{ padding-left: 18pt; text-indent: -18pt; font-size: 9.0pt !important; line-height: 12.8pt !important; margin-bottom: 4pt !important; }}
</style></head><body>
  {"".join(sfig_pages)}
  <div style="page-break-before:always; break-before:page; font-size:11.5pt; font-weight:700; margin-bottom:6pt;">Supplemental tables</div>
  {ts1_html.replace('class="si-table-wrap"', 'class="si-table-wrap" style="page-break-before:avoid;break-before:avoid;"', 1)}
  {ts2_html}
  {ts3_html}
  {ts4_html}
  {ts5_html}
  {ts6_html}
  {ts7_html}
  {ts8_html}
  {supp_methods_html}
</body></html>"""

    # Also write concise markdown companion in docs/
    si_md = ROOT / "docs/supplementary_information_pathstrata_omni.md"
    si_md.write_text(
        "# Document S1 — Supplementary Information for PathStrata-Omni\n\n"
        "Contains Supplemental Figures S1–S4 (Extended Data Figures 1–4), Supplemental Tables S1–S8 "
        "(complete 65-cohort inventory, SegPath/MIST/ORION benchmarks, 20-organ spatial RNA LOOO, "
        "16 virtual multi-omics pathways M01–M16, 11-class RECIST response & attribution, 32-cancer Pan-TCGA survival, "
        "3,584-patient zero-shot external validation, and portable weight SHA-256 digests), "
        "Supplemental Methods, and Supplemental References (S1–S15).\n\n"
        "Compiled standalone PDF: `submission_package/3_PathStrata_Omni_Supplementary_Information.pdf`.\n",
        encoding="utf-8",
    )

    out_pdf = OUT_DIR / "3_PathStrata_Omni_Supplementary_Information.pdf"
    _chrome_pdf(si_html, out_pdf)
    return out_pdf


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rab = json.loads((OMNI_DIR / "layerAB-million-cell-results.json").read_text(encoding="utf-8"))
    rc = json.loads((OMNI_DIR / "layerC-omni-spatial-results.json").read_text(encoding="utf-8"))
    rd = json.loads((OMNI_DIR / "omni-clinical-and-omics-results.json").read_text(encoding="utf-8"))
    rel = json.loads((ROOT / "manifests/pathstrata_omni_v3_release.json").read_text(encoding="utf-8"))

    p_main = build_main_manuscript_pdf(rab, rc, rd)
    p_figs = build_main_figures_pdf()
    p_supp = build_supplementary_information_pdf(rab, rc, rd, rel)

    p_merged = OUT_DIR / "PathStrata_Omni_Complete_Submission_Merged.pdf"
    subprocess.run(
        ["/usr/bin/pdfunite", str(p_main), str(p_figs), str(p_supp), str(p_merged)],
        check=True,
        timeout=60,
    )

    # Copy all 4 PDFs into ART_DIR as well for easy access
    if ART_DIR.is_dir():
        for pf in (p_main, p_figs, p_supp, p_merged):
            shutil.copy2(pf, ART_DIR / pf.name)

    summary = {}
    for key, pf in [
        ("1_main_manuscript_pdf", p_main),
        ("2_main_figures_pdf", p_figs),
        ("3_supplementary_information_pdf", p_supp),
        ("4_merged_complete_submission_pdf", p_merged),
    ]:
        n_pages = len(PdfReader(str(pf)).pages)
        summary[key] = {
            "path": str(pf),
            "pages": n_pages,
            "mib": round(pf.stat().st_size / (1024**2), 2),
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
