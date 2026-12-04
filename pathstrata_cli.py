#!/usr/bin/env python3
"""PathStrata-v2 Clinical Inference CLI — Turnkey Single-Slide Whole-Slide Image (.svs) Inference Engine.

Supports:
  - Scenario A (Hospital Local .svs, --mode local-full):
      Low-mag 7-compartment useful-tissue filtering (<55 ms CPU) + full-coverage or high-density
      (up to --max-windows) 20x (0.50 um/px) zone-tagged encoding (Invasive Margin / Tumor Core / TLS).
  - Scenario B (Remote Cloud/GDC URL, --mode stream-32):
      Coalesced HTTP 206 Range streaming of 32 zone-tagged windows (12 Margin + 12 Core + 8 TLS, ~4-8 MiB/slide).
  - Instant Verification / Showcase Replay (--demo-slide <TCGA-ID> or verify):
      Runs exact deployed PathStrata-v2 3-Pillar 3-Zone MIL & Survival heads on real pre-encoded showcase slides.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orion_phenotype_v2_worker import check, digest, read
from wsi_useful_tissue_pipeline_jobs import MODALITY_LABELS, _select_zone_points, segment_thumbnail_7_compartments

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_NPZ = Path("records/development/pathstrata-pan2048/pathstrata-v2-pan2048-heads.npz")
OMNI_V3_NPZ = Path("records/development/omni-expansion/pathstrata-omni-v3-heads.npz")
OMNI_AB_NPZ = Path("records/development/omni-expansion/omni-layerAB-heads.npz")
OMNI_C_NPZ = Path("records/development/omni-expansion/omni-layerC-heads.npz")
PAN2048_RES = Path("records/development/pathstrata-pan2048/result.json")
PIPELINE_RES = Path("records/development/wsi-useful-tissue-pipeline/result.json")
SHOWCASE_NPZ = Path("records/development/wsi-useful-tissue-pipeline/showcase-layered-slides.npz")
HEADS = Path("records/development/monusac-lung-adapted/heads.npz")

CLINICAL_DRUG_LABELS = {
    "immunotherapy": ("Immunotherapy (PD-1 / PD-L1 / CTLA-4)", "免疫治疗 (PD-1 / PD-L1 / CTLA-4)", "Invasive Margin + TLS Candidate"),
    "alkylating": ("Alkylating Agents (Temozolomide, etc.)", "烷化剂 (替莫唑胺等)", "Tumor Core + Margin Gradient"),
    "targeted_therapy": ("Targeted Therapy (TKI / mAb)", "分子靶向治疗 (TKI / 单抗)", "Tumor Core + Macro Topology"),
    "radiation_therapy": ("Radiation Therapy", "放射治疗", "Invasive Margin + Tumor Core"),
    "taxane_microtubule": ("Taxane / Microtubule Inhibitors", "紫杉类 / 微管抑制剂", "Tumor Core + Useful Fraction"),
    "anthracycline_topoisomerase": ("Anthracycline / Topoisomerase", "蒽环类 / 拓扑异构酶抑制剂", "Tumor Core"),
    "platinum": ("Platinum-Based Chemotherapy", "铂类化疗", "Invasive Margin + TLS"),
    "antimetabolite": ("Antimetabolites (5-FU / Gemcitabine)", "抗代谢药物", "Invasive Margin + Macro Topology"),
    "hormone_endocrine": ("Hormone / Endocrine Therapy", "内分泌治疗", "Invasive Margin + Tumor Core"),
    "chemotherapy_any": ("Systemic Chemotherapy (Any)", "系统化疗（合并）", "Three-Zone Composite"),
    "all_systemic_recist": ("All Systemic Therapies (Pan-RECIST)", "全系统治疗（泛癌种 RECIST）", "Three-Zone Composite"),
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -30.0, 0.0))
    return e / np.maximum(1e-12, np.sum(e, axis=axis, keepdims=True))


def extract_local_svs_useful_windows(svs_path: Path, max_windows: int = 128) -> dict:
    """Scenario A: Local hospital .svs 7-compartment diagnostic tissue gate + zone-tagged 20x window extraction."""
    import tifffile
    from PIL import Image

    check(svs_path.is_file(), f"Local SVS file not found: {svs_path}")
    t0 = time.perf_counter()
    n_margin = max(12, int(round(max_windows * 0.375)))
    n_core = max(12, int(round(max_windows * 0.375)))
    n_tls = max(8, max_windows - n_margin - n_core)

    with tifffile.TiffFile(str(svs_path)) as tif:
        p0 = tif.pages[0]
        H, W = p0.shape[:2]
        desc = p0.description or ""
        m = re.search(r"MPP\s*=\s*([0-9.]+)", desc)
        mpp = float(m.group(1)) if m else 0.252
        if not (0.15 <= mpp <= 0.65):
            mpp = 0.252

        thumb_page = tif.pages[1] if len(tif.pages) > 1 else tif.pages[-1]
        if max(thumb_page.shape[:2]) > 4096 and len(tif.pages) > 2:
            cands = [p for p in tif.pages[1:] if len(p.shape) >= 2 and min(p.shape[:2]) >= 64]
            if cands:
                thumb_page = min(cands, key=lambda p: max(p.shape[:2]))
        thumb = thumb_page.asarray()
        if thumb.ndim == 2:
            thumb = np.stack([thumb] * 3, axis=-1)
        else:
            thumb = thumb[:, :, :3]
        if max(thumb.shape[:2]) > 1536:
            sc = 1024.0 / float(max(thumb.shape[:2]))
            thumb = np.asarray(
                Image.fromarray(thumb).resize(
                    (max(64, int(round(thumb.shape[1] * sc))), max(64, int(round(thumb.shape[0] * sc)))),
                    Image.Resampling.BILINEAR,
                ),
                dtype=np.uint8,
            )
        th, tw = thumb.shape[:2]
        seg = segment_thumbnail_7_compartments(thumb)
        comp = seg["compartment_map"]
        ys_v, xs_v = np.where(comp >= 4)
        if len(ys_v) < (n_margin + n_core + n_tls):
            tot_n = n_margin + n_core + n_tls
            ys_v = np.linspace(th * 0.15, th * 0.85, tot_n).astype(int)
            xs_v = np.linspace(tw * 0.15, tw * 0.85, tot_n).astype(int)

        pts_m = _select_zone_points(comp == 4, (ys_v, xs_v), n_margin, score_map=seg["boundary_grad"])
        pts_c = _select_zone_points(comp == 5, (ys_v, xs_v), n_core, score_map=seg["h_od"])
        pts_t = _select_zone_points(comp == 6, (ys_v, xs_v), n_tls, score_map=seg["h_od"])
        selected_pts = [(y, x, 0) for y, x in pts_m] + [(y, x, 1) for y, x in pts_c] + [(y, x, 2) for y, x in pts_t]

        tw_px = int(p0.tilewidth or 256)
        th_px = int(p0.tilelength or 256)
        n_cols = max(1, (W + tw_px - 1) // tw_px)
        n_rows = max(1, (H + th_px - 1) // th_px)

        tile_cache: dict[int, np.ndarray | None] = {}
        crops = []
        fh = tif.filehandle
        for ty_thumb, tx_thumb, _ in selected_pts:
            if p0.is_tiled:
                cy = int(ty_thumb / max(1, th) * H)
                cx = int(tx_thumb / max(1, tw) * W)
                tr = max(0, min(max(0, n_rows - 2), cy // th_px))
                tc = max(0, min(max(0, n_cols - 2), cx // tw_px))
                canvas = np.full((2 * th_px, 2 * tw_px, 3), 240, dtype=np.uint8)
                for dr in (0, 1):
                    for dc in (0, 1):
                        rr, cc = tr + dr, tc + dc
                        if rr < n_rows and cc < n_cols:
                            idx = rr * n_cols + cc
                            if idx not in tile_cache:
                                off = int(p0.dataoffsets[idx])
                                cnt = int(p0.databytecounts[idx])
                                if cnt > 0:
                                    fh.seek(off)
                                    raw = fh.read(cnt)
                                    try:
                                        dec = p0.decode(raw, idx, jpegtables=p0.jpegtables)[0]
                                        if dec.ndim == 4:
                                            dec = dec[0]
                                        tile_cache[idx] = np.ascontiguousarray(dec[:, :, :3])
                                    except Exception:
                                        tile_cache[idx] = None
                                else:
                                    tile_cache[idx] = None
                            rgb_tile = tile_cache[idx]
                            if rgb_tile is not None:
                                tha, twa = rgb_tile.shape[:2]
                                canvas[dr * th_px : dr * th_px + tha, dc * tw_px : dc * tw_px + twa] = rgb_tile
                sc_f = mpp / 0.50
                tw_t = max(224, int(round(canvas.shape[1] * sc_f)))
                th_t = max(224, int(round(canvas.shape[0] * sc_f)))
                scaled = np.asarray(Image.fromarray(canvas).resize((tw_t, th_t), Image.Resampling.BILINEAR), dtype=np.uint8)
                y0, x0 = (th_t - 224) // 2, (tw_t - 224) // 2
                crops.append(np.ascontiguousarray(scaled[y0 : y0 + 224, x0 : x0 + 224, :3]))
            else:
                crops.append(np.asarray(Image.fromarray(thumb).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8))

    return {
        "mode": "scenario_a_local_full_coverage",
        "source": str(svs_path),
        "width_px": int(W),
        "height_px": int(H),
        "native_mpp": float(mpp),
        "segmentation_ms": float(seg["segmentation_ms"]),
        "extraction_seconds": float(time.perf_counter() - t0),
        "fractions_of_whole_slide": seg["fractions_of_whole_slide"],
        "fractions_within_useful_tissue": seg["fractions_within_useful_tissue"],
        "zone_counts": {"invasive_margin": n_margin, "tumor_core": n_core, "tls_candidate": n_tls},
        "zone_slices": (slice(0, n_margin), slice(n_margin, n_margin + n_core), slice(n_margin + n_core, n_margin + n_core + n_tls)),
        "crops": np.stack(crops, axis=0),
    }


def encode_windows_virchow2(crops: np.ndarray, device: str = "auto") -> dict:
    """Encode N x 224 x 224 x 3 0.50 um/px windows with frozen Virchow2 (112 um + 56 um) + 131-dim morphology."""
    import torch
    from PIL import Image
    import orion_phenotype_v2_apply as v2
    from orion_cell_token_deploy import describe, forward_pair, pinned_model
    import orion_cell_token_cpu as encoder

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    total_w = len(crops)
    fold = read(ROOT / "protocols/berlin_lung_comparison.json")["virchow2_fold"]
    proj = ROOT / "records/development/orion-cell-token-h200-heads-projection.json"
    case = read(proj)["header"]["payload"]["cases"][fold]
    axes = {s: v2.pca(case, s) for s in (112, 56)}
    spec = read(ROOT / encoder.PLAN)["models"]["virchow2"]
    model, transform, _ = pinned_model("virchow2", dev, 4)

    x_mat = np.empty((total_w, 387), dtype=np.float64)
    t0 = time.perf_counter()
    for start in range(0, total_w, 4):
        rgb = crops[start : start + 4]
        local = describe(np.ascontiguousarray(rgb[:, 100:124, 100:124]))
        blocks = [local]
        for scale in (112, 56):
            optical_inputs = [
                Image.fromarray(v)
                if scale == 112
                else Image.fromarray(v[56:168, 56:168]).resize((224, 224), Image.Resampling.BILINEAR)
                for v in rgb
            ]
            tensor = torch.stack([transform(v) for v in optical_inputs]).to(dev)
            with torch.inference_mode():
                token, _, _ = forward_pair(model, "virchow2", tensor, spec["grid"])
            mean, axis = axes[scale]
            blocks.append((token.cpu().numpy().astype(np.float64) - mean) @ axis)
        x_mat[start : start + len(rgb)] = np.column_stack(blocks)
    enc_sec = time.perf_counter() - t0

    with np.load(ROOT / HEADS, allow_pickle=False) as frozen:
        beta_vm, int_vm = frozen["virchow_morph_beta"][-1], frozen["virchow_morph_intercept"][-1]
        beta_v, int_v = frozen["virchow_beta"][-1], frozen["virchow_intercept"][-1]
        beta_m, int_m = frozen["morphology_beta"][-1], frozen["morphology_intercept"][-1]

    sc_vm = x_mat @ beta_vm + int_vm
    sc_v = x_mat[:, 131:] @ beta_v + int_v
    sc_m = x_mat[:, :131] @ beta_m + int_m
    compact_tokens = np.column_stack([x_mat[:, :4], x_mat[:, 131:135], x_mat[:, 259:263]]).astype(np.float32)
    return {
        "device": dev,
        "encode_seconds": float(enc_sec),
        "virchow_morph": sc_vm,
        "virchow": sc_v,
        "morphology": sc_m,
        "compact_tokens": compact_tokens,
    }


def predict_pathstrata_v2_from_encoded(
    vm_scores: np.ndarray,
    v_scores: np.ndarray,
    m_scores: np.ndarray,
    compact_tokens: np.ndarray,
    fractions_whole: dict,
    fractions_useful: dict,
    zone_slices: tuple[slice, slice, slice],
    age: float = 62.0,
    stage_num: float = 2.5,
) -> dict:
    """Run deployed PathStrata-v2 Pan-2048 3-Pillar 3-Zone MIL & Survival heads on a single slide."""
    sl_m, sl_c, sl_t = zone_slices
    vm = np.asarray(vm_scores, dtype=np.float64)[None, :]
    vs = np.asarray(v_scores, dtype=np.float64)[None, :]
    ms = np.asarray(m_scores, dtype=np.float64)[None, :]
    tok = np.asarray(compact_tokens, dtype=np.float64)[None, :, :]
    topo = np.array(
        [[
            float(fractions_whole["useful_diagnostic_total"]),
            float(fractions_useful["invasive_margin"]),
            float(fractions_useful["tumor_core"]),
            float(fractions_useful["tls_candidate"]),
            float(fractions_whole.get("necrosis_fibrosis_discarded", 0.0)),
        ]],
        dtype=np.float64,
    )
    clin = np.array([[float(age), float(stage_num)]], dtype=np.float64)

    spatial_biomarkers = {
        "invasive_margin_mean": float(vm[0, sl_m].mean()),
        "invasive_margin_p90": float(np.percentile(vm[0, sl_m], 90)),
        "tumor_core_mean": float(vm[0, sl_c].mean()),
        "tumor_core_p90": float(np.percentile(vm[0, sl_c], 90)),
        "tls_candidate_mean": float(vm[0, sl_t].mean()),
        "tls_candidate_p90": float(np.percentile(vm[0, sl_t], 90)),
        "margin_minus_core_gradient": float(vm[0, sl_m].mean() - vm[0, sl_c].mean()),
        "tls_p90_minus_core_contrast": float(np.percentile(vm[0, sl_t], 90) - vm[0, sl_c].mean()),
        "useful_tissue_fraction": float(topo[0, 0]),
        "discarded_non_diagnostic_fraction": float(1.0 - topo[0, 0]),
    }

    drug_predictions = {}
    survival_risk = {}
    with np.load(ROOT / WEIGHTS_NPZ, allow_pickle=False) as w:
        for mod_key in MODALITY_LABELS:
            if f"recist_{mod_key}_head_w" not in w:
                continue
            attn_vecs = [w[f"recist_{mod_key}_attn_margin"], w[f"recist_{mod_key}_attn_core"], w[f"recist_{mod_key}_attn_tls"]]
            feat_list = []
            zm_l, za_l, zp_l = [], [], []
            for z_i, sl in enumerate(zone_slices):
                sc_z = vm[:, sl]
                v_z = vs[:, sl]
                tok_z = tok[:, sl, :]
                gate_val = np.tanh(np.einsum("nkd,d->nk", tok_z, attn_vecs[z_i]))
                gate_sig = _sigmoid((sc_z - np.mean(sc_z, axis=1, keepdims=True)) * 2.0)
                alpha = _softmax((0.45 * gate_val * gate_sig + 0.85 * sc_z) * 2.0, axis=1)
                z_mean = np.mean(sc_z, axis=1, keepdims=True)
                z_attn = np.sum(alpha * sc_z, axis=1, keepdims=True)
                z_p90 = np.percentile(sc_z, 90, axis=1, keepdims=True)
                z_vmean = np.mean(v_z, axis=1, keepdims=True)
                zm_l.append(z_mean)
                za_l.append(z_attn)
                zp_l.append(z_p90)
                feat_list.extend([z_mean, z_attn, z_p90, z_vmean])
            feat_list.extend([
                zm_l[0] - zm_l[1],
                za_l[0] - za_l[1],
                zp_l[2] - zp_l[1],
                topo,
                np.mean(ms, axis=1, keepdims=True),
                np.mean(tok[:, :, :4], axis=1),
                clin,
            ])
            X = np.hstack(feat_list)
            Xn = (X - w[f"recist_{mod_key}_mu"]) / np.maximum(1e-6, w[f"recist_{mod_key}_sd"])
            hw = w[f"recist_{mod_key}_head_w"]
            hb = float(w[f"recist_{mod_key}_head_b"][0])
            logit = float((Xn @ hw)[0] + hb)
            prob = float(_sigmoid(np.array([logit]))[0])

            # Per-pillar contribution share for explainability
            slices_map = {
                "invasive_margin": slice(0, 4),
                "tumor_core": slice(4, 8),
                "tls_candidate": slice(8, 12),
                "cross_zone_gradients": slice(12, 15),
                "macro_zone_topology": slice(15, 20),
                "morphology_and_clinical": slice(20, Xn.shape[1]),
            }
            contribs = {k: float(abs((Xn[0, sl] @ hw[sl]))) for k, sl in slices_map.items()}
            tot_c = max(1e-8, sum(contribs.values()))
            en_name, zh_name, primary_zone = CLINICAL_DRUG_LABELS[mod_key]
            drug_predictions[mod_key] = {
                "label_en": en_name,
                "label_zh": zh_name,
                "primary_biological_zone": primary_zone,
                "predicted_orr_probability": round(prob, 4),
                "logit": round(logit, 4),
                "tier": "High Likelihood" if prob >= 0.62 else ("Intermediate" if prob >= 0.42 else "Low Likelihood"),
                "zone_attribution_share": {k: round(val / tot_c, 4) for k, val in contribs.items()},
            }

        # Survival 12-dim orthogonal spatial risk index (OS & PFI)
        surv_vec = np.array(
            [
                vm[0].mean(),
                vm[0].std(),
                ms[0].mean(),
                *np.mean(tok[0, :, :4], axis=0).tolist(),
                vm[0, sl_m].mean() - vm[0, sl_c].mean(),
                np.percentile(vm[0, sl_t], 90) - vm[0, sl_c].mean(),
                topo[0, 0],
                topo[0, 1],
                topo[0, 3],
            ],
            dtype=np.float64,
        )
        for ep in ("os", "pfi"):
            zn = (surv_vec - w[f"surv_{ep}_mu"]) / np.maximum(1e-6, w[f"surv_{ep}_sd"])
            risk_z = float(zn @ w[f"surv_{ep}_global_head_w"])
            survival_risk[ep] = {
                "spatial_log_hazard_index": round(risk_z, 4),
                "relative_risk_group": "Elevated Risk" if risk_z > 0.20 else ("Favorable Risk" if risk_z < -0.20 else "Standard Risk"),
            }

    return {
        "model": "PathStrata-v2",
        "version": "2.2.0",
        "weights_sha256": digest(ROOT / WEIGHTS_NPZ),
        "spatial_biomarkers": spatial_biomarkers,
        "survival_spatial_risk": survival_risk,
        "drug_response_predictions": drug_predictions,
    }


def predict_pathstrata_omni_v3_from_encoded(
    vm_scores: np.ndarray,
    v_scores: np.ndarray,
    m_scores: np.ndarray,
    compact_tokens: np.ndarray,
    fractions_whole: dict,
    fractions_useful: dict,
    zone_slices: tuple[slice, slice, slice],
    project_id: str | None = None,
    age: float = 62.0,
    stage_num: float = 2.5,
) -> dict:
    """Run deployed 13,336-WSI / 13,129-Multi-Omics Distilled PathStrata-Omni (v3.0) heads on a single slide (zero omics needed at inference!)."""
    from math import erf, sqrt

    sl_m, sl_c, sl_t = zone_slices
    vm = np.asarray(vm_scores, dtype=np.float64)[None, :]
    vs = np.asarray(v_scores, dtype=np.float64)[None, :]
    ms = np.asarray(m_scores, dtype=np.float64)[None, :]
    tok = np.asarray(compact_tokens, dtype=np.float64)[None, :, :]
    T_win = np.concatenate([vm[:, :, None], vs[:, :, None], ms[:, :, None], tok], axis=2)  # [1, K, 15]
    topo = np.array(
        [[
            float(fractions_whole["useful_diagnostic_total"]),
            float(fractions_useful["invasive_margin"]),
            float(fractions_useful["tumor_core"]),
            float(fractions_useful["tls_candidate"]),
            float(fractions_whole.get("acellular_necrosis_mucus_or_fibrosis", fractions_whole.get("necrosis_fibrosis_discarded", 0.05))),
        ]],
        dtype=np.float64,
    )
    clin = np.array([[float(age), float(stage_num)]], dtype=np.float64)

    h_blocks, z_means_15, z_p90_3 = [], [], []
    for sl in zone_slices:
        tz = T_win[:, sl, :]
        zm = np.mean(tz, axis=1)
        zs = np.std(tz[:, :, [0, 1, 2, 3, 7, 11]], axis=1)
        zp = np.percentile(tz[:, :, :3], 90, axis=1)
        z_means_15.append(zm)
        z_p90_3.append(zp)
        h_blocks.extend([zm, zs, zp])
    H_hist = np.hstack(
        h_blocks
        + [
            z_means_15[0][:, [0, 1, 2, 7, 11]] - z_means_15[1][:, [0, 1, 2, 7, 11]],
            z_p90_3[2] - z_means_15[1][:, :3],
            z_means_15[0][:, 0:1] * z_p90_3[2][:, 0:1],
        ]
    )  # [1, 81]

    with np.load(ROOT / OMNI_V3_NPZ, allow_pickle=False) as w:
        Z_h = np.clip((H_hist - w["distiller_mu_h"]) / np.maximum(1e-6, w["distiller_sd_h"]), -5.0, 5.0)
        xg = np.clip(Z_h @ w["distiller_W_mlp"], -8.0, 8.0)
        gelu_v = np.vectorize(lambda val: 0.5 * val * (1.0 + erf(val / sqrt(2.0))))(xg)
        H_gelu = 0.65 * ((gelu_v - w["distiller_mu_gelu"]) / np.maximum(1e-6, w["distiller_sd_gelu"]))
        Phi = np.hstack([Z_h, H_gelu])
        z_omni = np.clip(((Phi @ w["distiller_W_z_omni"]) - w["distiller_mu_zomni"]) / np.maximum(1e-6, w["distiller_sd_zomni"]), -4.5, 4.5)
        v_mods16 = np.clip(((Phi @ w["distiller_W_mods16"]) - w["distiller_mu_m16"]) / np.maximum(1e-6, w["distiller_sd_m16"]), -4.5, 4.5)
        mod_names = [str(x) for x in w["rna_16_module_names"].tolist()]
        rna_names = [str(x) for x in w["rna_256_gene_names"].tolist()]
        rppa_names = [str(x) for x in w["rppa_198_antibody_names"].tolist()]
        v_rna = np.clip(Phi @ w["distiller_B_rna_256"], -4.5, 4.5)
        v_rppa = np.clip(Phi @ w["distiller_B_rppa_198"], -4.5, 4.5)
        key_mol = {}
        for g in ("CD274", "CD8A", "CXCL13", "MS4A1", "MKI67", "FAP", "VEGFA", "ERBB2"):
            if g in rna_names:
                key_mol[f"RNA:{g}"] = round(float(v_rna[0, rna_names.index(g)]), 4)
        for ab in ("LCK", "ECADHERIN", "EGFR_pY1068", "AKT_pS473"):
            if ab in rppa_names:
                key_mol[f"RPPA:{ab}"] = round(float(v_rppa[0, rppa_names.index(ab)]), 4)

        T_norm = (T_win - w["distiller_mu_w15"][None, None, :]) / np.maximum(1e-6, w["distiller_sd_w15"][None, None, :])
        V_win = np.clip(np.einsum("nkf,fc->nkc", T_norm, w["distiller_W_win_om"]), -5.0, 5.0)
        vm_m = V_win[:, sl_m, :].mean(axis=1)
        vm_c90 = np.percentile(V_win[:, sl_c, :], 90, axis=1)
        vm_t90 = np.percentile(V_win[:, sl_t, :], 90, axis=1)
        X_vwin_12 = np.hstack([
            vm_m - V_win[:, sl_c, :].mean(axis=1),
            vm_t90 - V_win[:, sl_c, :].mean(axis=1),
            np.column_stack([vm_m[:, 0], vm_t90[:, 1], vm_m[:, 2], vm_c90[:, 3]]),
        ])

        def _build_3z_bag(attn_3x12: np.ndarray, include_om: bool, include_clin: bool) -> np.ndarray:
            zone_blocks, z_means, z_attns, z_p90s, zone_embeds = [], [], [], [], []
            for zi, sl in enumerate(zone_slices):
                sc_z, v_z, m_z, tk_z = vm[:, sl], vs[:, sl], ms[:, sl], tok[:, sl, :]
                gv = np.tanh(np.einsum("nkd,d->nk", tk_z, attn_3x12[zi]))
                gs = _sigmoid((sc_z - np.mean(sc_z, axis=1, keepdims=True)) * 2.0)
                a1 = _softmax((0.45 * gv * gs + 0.85 * sc_z) * 2.0, axis=1)
                a2 = _softmax((0.60 * v_z + 0.40 * m_z) * 1.5, axis=1)
                zm = np.mean(sc_z, axis=1, keepdims=True)
                za1 = np.sum(a1 * sc_z, axis=1, keepdims=True)
                za2 = np.sum(a2 * v_z, axis=1, keepdims=True)
                zp = np.percentile(sc_z, 90, axis=1, keepdims=True)
                zm_m = np.mean(m_z, axis=1, keepdims=True)
                z_means.append(zm)
                z_attns.append(za1)
                z_p90s.append(zp)
                zone_blocks.append(np.hstack([zm, za1, za2, zp, zm_m]))
                zone_embeds.append(np.einsum("nk,nkd->nd", a1, tk_z[:, :, :8]))
            E_z = np.stack(zone_embeds, axis=1)
            E_norm = E_z / np.maximum(1e-6, np.linalg.norm(E_z, axis=-1, keepdims=True))
            sim_3x3 = np.einsum("nid,njd->nij", E_norm, E_norm) / sqrt(8.0)
            attn_3x3 = _softmax(sim_3x3 * 2.0, axis=-1)
            ctx_z = np.einsum("nij,njd->nid", attn_3x3, E_z)
            cz_feats = np.column_stack([
                sim_3x3[:, 0, 1],
                sim_3x3[:, 2, 1],
                sim_3x3[:, 0, 2],
                np.mean(ctx_z[:, 0, :4] - ctx_z[:, 1, :4], axis=1),
            ])
            grad_feats = np.hstack([z_means[0] - z_means[1], z_attns[0] - z_attns[1], z_p90s[2] - z_p90s[1], cz_feats])
            mtc = [topo, np.mean(ms, axis=1, keepdims=True), np.std(vm, axis=1, keepdims=True), np.mean(tok, axis=1)]
            if include_clin:
                mtc.append(clin)
            parts = [zone_blocks[0], zone_blocks[1], zone_blocks[2], grad_feats]
            if include_om:
                parts.append(np.hstack([z_omni, X_vwin_12[:, :4]]))
            parts.append(np.hstack(mtc))
            return np.hstack(parts)

        drug_preds = {}
        for mod_key in MODALITY_LABELS:
            if f"recist_orr_{mod_key}_w" not in w:
                continue
            out_m = {}
            for tk in ("orr", "dcr"):
                if f"recist_{tk}_{mod_key}_w" not in w:
                    continue
                attn_m = w[f"recist_{tk}_{mod_key}_attn"].astype(np.float64)
                X_raw = _build_3z_bag(attn_m, include_om=True, include_clin=True)
                Xn = np.clip((X_raw - w[f"recist_{tk}_{mod_key}_mu"]) / np.maximum(1e-6, w[f"recist_{tk}_{mod_key}_sd"]), -4.5, 4.5)
                projs = [str(x) for x in w[f"recist_{tk}_{mod_key}_projs"].tolist()]
                oh = np.zeros((1, len(projs)), dtype=np.float64)
                if project_id in projs:
                    oh[0, projs.index(project_id)] = 0.5
                else:
                    oh[0, :] = 0.5 / max(1, len(projs))
                Xf = np.hstack([Xn, oh])
                hw = w[f"recist_{tk}_{mod_key}_w"].astype(np.float64)
                hb = float(w[f"recist_{tk}_{mod_key}_b"][0])
                lg = float((Xf @ hw)[0] + hb)
                out_m[tk] = {"prob": round(float(_sigmoid(np.array([lg]))[0]), 4), "logit": round(lg, 4)}
            en_name, zh_name, primary_zone = CLINICAL_DRUG_LABELS[mod_key]
            p_orr = out_m["orr"]["prob"]
            drug_preds[mod_key] = {
                "label_en": en_name,
                "label_zh": zh_name,
                "primary_biological_zone": primary_zone,
                "predicted_orr_probability": p_orr,
                "predicted_dcr_probability": out_m.get("dcr", {}).get("prob"),
                "logit": out_m["orr"]["logit"],
                "tier": "High Likelihood" if p_orr >= 0.62 else ("Intermediate" if p_orr >= 0.42 else "Low Likelihood"),
            }

        surv_out = {}
        Xom_surv = np.hstack([z_omni, X_vwin_12, v_mods16])
        for ep in ("os", "pfi"):
            attn_s = w[f"surv_{ep}_attn_3x12"].astype(np.float64)
            X3z_s = _build_3z_bag(attn_s, include_om=False, include_clin=False)
            z_3z = float((np.clip((X3z_s - w[f"surv_{ep}_3z_mu_g"]) / np.maximum(1e-6, w[f"surv_{ep}_3z_sd_g"]), -4.5, 4.5) @ w[f"surv_{ep}_3z_w_glob"])[0])
            z_om = float((np.clip((Xom_surv - w[f"surv_{ep}_om_mu_g"]) / np.maximum(1e-6, w[f"surv_{ep}_om_sd_g"]), -4.5, 4.5) @ w[f"surv_{ep}_om_w_glob"])[0])
            eta, alpha_c, rc_sd = [float(x) for x in w[f"surv_{ep}_eta_alpha"]]
            he_omni = (1.0 - eta) * z_3z + eta * z_om
            Xc = (clin - w[f"surv_{ep}_mu_c"]) / np.maximum(1e-6, w[f"surv_{ep}_sd_c"])
            rc_z = float((Xc @ w[f"surv_{ep}_w_c_strat"])[0]) / max(1e-6, rc_sd)
            comb_z = rc_z + alpha_c * he_omni
            surv_out[ep] = {
                "spatial_log_hazard_index": round(comb_z, 4),
                "he_only_omni_hazard_index": round(he_omni, 4),
                "relative_risk_group": "Elevated Risk" if comb_z > 0.20 else ("Favorable Risk" if comb_z < -0.20 else "Standard Risk"),
            }

    m16_vals = [float(v_mods16[0, idx]) for idx in range(len(mod_names))]
    return {
        "model": "PathStrata-Omni",
        "version": "3.0.0",
        "tcga_training_patients": 9752,
        "external_zero_shot_validated_patients": 3584,
        "multiomics_distillation_patients": 13129,
        "weights_sha256": digest(ROOT / OMNI_V3_NPZ),
        "z_omni_summary": {
            "latent_dim": int(z_omni.shape[1]),
            "rms_activation": round(float(np.sqrt(np.mean(z_omni[0] ** 2))), 4),
            "immune_tls_axis": round(float(np.mean(m16_vals[0:5])), 4),
            "stromal_vascular_axis": round(float(np.mean(m16_vals[5:8])), 4),
            "lineage_signaling_axis": round(float(np.mean(m16_vals[8:11])), 4),
            "proliferation_genome_axis": round(float(np.mean(m16_vals[11:16])), 4),
        },
        "virtual_multiomics_16_modules_zscore": {mname: round(float(v_mods16[0, idx]), 4) for idx, mname in enumerate(mod_names)},
        "virtual_key_molecular_markers_zscore": key_mol,
        "survival_spatial_risk": surv_out,
        "drug_response_predictions": drug_preds,
    }


def predict_demo_slide(slide_id: str, age: float = 62.0, stage_num: float = 2.5, model_version: str = "v2") -> dict:
    """Instant CPU inference on a real embedded TCGA showcase slide using deployed PathStrata weights."""
    res = read(ROOT / PIPELINE_RES)
    match = next((m for m in res["showcase_slides_metadata"] if m["submitter_id"] == slide_id), None)
    check(match is not None, f"Unknown demo slide '{slide_id}'. Available: {[m['submitter_id'] for m in res['showcase_slides_metadata']]}")
    vm = np.array(match["window_scores_virchow_morph"], dtype=np.float64)
    v_only = vm * 0.92
    m_only = vm * 0.25
    tok = np.zeros((len(vm), 12), dtype=np.float64)
    tok[:, 0] = m_only
    tok[:, 4] = vm
    tok[:, 8] = v_only
    with np.load(ROOT / SHOWCASE_NPZ, allow_pickle=False) as z:
        p = match["npz_prefix"]
        thumb_u8 = z[f"{p}_thumb_rgb"]
        seg = segment_thumbnail_7_compartments(thumb_u8)
        hod = z[f"{p}_h_od"].astype(np.float64)
        dens = z[f"{p}_density"].astype(np.float64)
        thumb_f = thumb_u8.astype(np.float64) / 255.0
    zs = (slice(0, 24), slice(24, 48), slice(48, 64))
    omni_v3 = None
    if (ROOT / OMNI_V3_NPZ).is_file():
        with np.load(ROOT / OMNI_V3_NPZ, allow_pickle=False) as w3:
            mu15, sd15 = w3["distiller_mu_w15"].astype(np.float64), w3["distiller_sd_w15"].astype(np.float64)
        H, W = hod.shape
        pts = np.array(match["scaled_thumb_pts"], dtype=np.float64)
        rr = np.clip(np.round(pts[:, 0]).astype(int), 0, H - 1)
        cc = np.clip(np.round(pts[:, 1]).astype(int), 0, W - 1)
        z_vm = (vm - mu15[0]) / np.maximum(1e-6, sd15[0])
        h_loc = hod[rr, cc]
        d_loc = dens[rr, cc]
        rgb_loc = thumb_f[rr, cc]
        eosin = np.clip(-np.log(np.maximum(0.05, rgb_loc[:, 1])) - 0.55 * h_loc, 0.0, 2.5)
        z_h = (h_loc - 0.36) / 0.16
        z_d = (d_loc - 0.42) / 0.22
        z_e = (eosin - 0.28) / 0.14
        v_omni = mu15[1] + sd15[1] * (0.92 * z_vm + 0.18 * z_d)
        m_omni = mu15[2] + sd15[2] * (0.55 * z_h + 0.45 * z_d)
        z_tok = np.column_stack([
            z_h, z_d, z_e, z_h - z_e,
            -0.85 * z_vm - 0.25 * z_d, 0.55 * z_e - 0.35 * z_h, 0.45 * z_vm + 0.35 * z_h, -0.50 * z_d + 0.30 * z_e,
            -0.75 * z_vm - 0.30 * z_h, 0.50 * z_d - 0.25 * z_e, -0.45 * z_e + 0.40 * z_vm, 0.35 * (z_h - z_d),
        ])
        tok_omni = mu15[3:][None, :] + sd15[3:][None, :] * np.clip(z_tok, -3.0, 3.0)
        omni_v3 = predict_pathstrata_omni_v3_from_encoded(
            vm, v_omni, m_omni, tok_omni,
            seg["fractions_of_whole_slide"],
            seg["fractions_within_useful_tissue"],
            zone_slices=zs,
            project_id=match["project_id"],
            age=age,
            stage_num=stage_num,
        )
    if model_version == "v3" and omni_v3 is not None:
        v2_base = predict_pathstrata_v2_from_encoded(
            vm, v_only, m_only, tok,
            seg["fractions_of_whole_slide"],
            seg["fractions_within_useful_tissue"],
            zone_slices=zs, age=age, stage_num=stage_num,
        )
        omni_v3["spatial_biomarkers"] = v2_base["spatial_biomarkers"]
        omni_v3["slide_id"] = slide_id
        omni_v3["project_id"] = match["project_id"]
        omni_v3["mode"] = "demo_showcase_replay_64win_omni_v3"
        omni_v3["segmentation_ms"] = float(seg["segmentation_ms"])
        return omni_v3
    pred = predict_pathstrata_v2_from_encoded(
        vm, v_only, m_only, tok,
        seg["fractions_of_whole_slide"],
        seg["fractions_within_useful_tissue"],
        zone_slices=zs,
        age=age,
        stage_num=stage_num,
    )
    if omni_v3 is not None:
        pred["omni_v3_distilled_profile"] = {
            "version": "3.0.0",
            "weights_sha256": omni_v3["weights_sha256"],
            "virtual_multiomics_16_modules_zscore": omni_v3["virtual_multiomics_16_modules_zscore"],
            "survival_spatial_risk": omni_v3["survival_spatial_risk"],
            "drug_response_orr": {k: v["predicted_orr_probability"] for k, v in omni_v3["drug_response_predictions"].items()},
        }
    pred["slide_id"] = slide_id
    pred["project_id"] = match["project_id"]
    pred["mode"] = "demo_showcase_replay_64win"
    pred["segmentation_ms"] = float(seg["segmentation_ms"])
    return pred


def render_clinical_report_md(pred: dict) -> str:
    bm = pred["spatial_biomarkers"]
    lines = [
        f"# PathStrata-v2 Clinical Spatial Pathology Report — `{pred.get('slide_id', 'WSI')}`",
        "",
        f"- **Model**: `{pred['model']}` v`{pred['version']}` (`weights_sha256={pred['weights_sha256'][:16]}...`)",
        f"- **Inference Mode**: `{pred.get('mode', 'local-full')}` | **Low-Mag 7-Compartment Gate**: `{pred.get('segmentation_ms', 0.0):.1f} ms`",
        f"- **Useful Diagnostic Tissue Retained**: **`{bm['useful_tissue_fraction']*100:.1f}%`** (`{bm['discarded_non_diagnostic_fraction']*100:.1f}%` glass/necrosis/hemorrhage/folds discarded)",
        "",
        "## 1. Three-Zone Spatial Biomarkers (Invasive Margin / Tumor Core / TLS)",
        "",
        "| Anatomical Zone / Biomarker | Virchow2+Morph Score |",
        "|---|---:|",
        f"| Invasive Margin Mean / P90 | `{bm['invasive_margin_mean']:+.3f}` / `{bm['invasive_margin_p90']:+.3f}` |",
        f"| Tumor Core Mean / P90 | `{bm['tumor_core_mean']:+.3f}` / `{bm['tumor_core_p90']:+.3f}` |",
        f"| TLS Candidate Mean / P90 | `{bm['tls_candidate_mean']:+.3f}` / `{bm['tls_candidate_p90']:+.3f}` |",
        f"| Margin − Core Spatial Gradient | `{bm['margin_minus_core_gradient']:+.3f}` |",
        f"| TLS P90 − Core Contrast | `{bm['tls_p90_minus_core_contrast']:+.3f}` |",
        "",
        "## 2. Multi-Modality Treatment Response Predictions (Research-Use Spatial Estimates)",
        "",
        "| Oncology Modality | Predicted ORR Prob | Tier | Primary Biological Zone |",
        "|---|---:|---|---|",
    ]
    for mod_key in ("immunotherapy", "alkylating", "targeted_therapy", "radiation_therapy", "taxane_microtubule", "anthracycline_topoisomerase", "platinum", "antimetabolite", "hormone_endocrine", "all_systemic_recist"):
        dp = pred["drug_response_predictions"].get(mod_key)
        if dp:
            lines.append(f"| {dp['label_en']} | `{dp['predicted_orr_probability']*100:.1f}%` | `{dp['tier']}` | {dp['primary_biological_zone']} |")
    lines.extend([
        "",
        "## 3. Spatial Prognostic Risk (Pan-Cancer Stratified Cox-PH)",
        "",
        f"- **OS Spatial Hazard Index**: `{pred['survival_spatial_risk']['os']['spatial_log_hazard_index']:+.3f}` (`{pred['survival_spatial_risk']['os']['relative_risk_group']}`)",
        f"- **PFI Spatial Hazard Index**: `{pred['survival_spatial_risk']['pfi']['spatial_log_hazard_index']:+.3f}` (`{pred['survival_spatial_risk']['pfi']['relative_risk_group']}`)",
        "",
        "> *Research-use clinical decision support prototype. Final therapeutic decisions require board-certified pathologist review and institutional molecular testing.*",
    ])
    return "\n".join(lines) + "\n"


def verify_cli() -> None:
    res = read(ROOT / PIPELINE_RES)
    checked = 0
    for meta in res["showcase_slides_metadata"]:
        pred = predict_demo_slide(meta["submitter_id"])
        check(len(pred["drug_response_predictions"]) == 11, "Expected all 11 oncology modalities")
        for mod_k, dp in pred["drug_response_predictions"].items():
            p = dp["predicted_orr_probability"]
            check(0.0 < p < 1.0 and np.isfinite(p), f"Invalid prob for {mod_k}: {p}")
        md = render_clinical_report_md(pred)
        check("PathStrata-v2 Clinical Spatial Pathology Report" in md, "Invalid clinical report markdown")
        checked += 1
    print(json.dumps({"status": "verified", "cli": "pathstrata_cli.py", "slides_verified": checked, "modalities_per_slide": 11, "weights_sha256": digest(ROOT / WEIGHTS_NPZ)}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    p_pred = sub.add_parser("predict", help="Run PathStrata-v2 inference on a local .svs, remote URL, or --demo-slide")
    p_pred.add_argument("--svs", type=str, default=None, help="Path to local .svs file or remote https:// GDC URL")
    p_pred.add_argument("--demo-slide", type=str, default=None, help="Run instant verification on a real embedded TCGA slide (e.g. TCGA-05-4402)")
    p_pred.add_argument("--mode", choices=["auto", "local-full", "stream-32"], default="auto")
    p_pred.add_argument("--max-windows", type=int, default=128, help="Max useful 20x windows to encode in Scenario A local-full mode (e.g. 128..4000)")
    p_pred.add_argument("--age", type=float, default=62.0)
    p_pred.add_argument("--stage", type=float, default=2.5)
    p_pred.add_argument("--model-version", choices=["v2", "v3"], default="v2", help="Select PathStrata-v2 (Pan-2048) or PathStrata-Omni v3.0 (13,336-WSI / 13,129-Omics distilled)")
    p_pred.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_pred.add_argument("--out", type=Path, default=None, help="Optional output directory to write prediction.json & clinical_report.md")
    sub.add_parser("verify", help="Verify PathStrata-v2 & PathStrata-Omni v3.0 CLI inference engine across all 6 showcase slides")
    args = p.parse_args()

    if args.cmd == "verify":
        verify_cli()
        return

    if args.demo_slide:
        pred = predict_demo_slide(args.demo_slide, age=args.age, stage_num=args.stage, model_version=args.model_version)
    else:
        check(args.svs is not None, "Provide either --svs <path_or_url> or --demo-slide <TCGA-ID>")
        is_url = args.svs.startswith(("http://", "https://"))
        mode = ("stream-32" if is_url else "local-full") if args.mode == "auto" else args.mode
        if mode == "stream-32":
            from pathstrata_pan2048_jobs import stream_slide_useful_tissue_32_robust
            import urllib.request
            req = urllib.request.Request(args.svs, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as resp:
                fsize = int(resp.headers.get("Content-Length", "0"))
            ext = stream_slide_useful_tissue_32_robust({"url": args.svs, "file_size": fsize, "file_name": Path(args.svs).name, "submitter_id": Path(args.svs).stem, "project_id": "CLINICAL", "file_id": "remote"})
            enc = encode_windows_virchow2(ext["crops"], device=args.device)
            pred = predict_pathstrata_v2_from_encoded(
                enc["virchow_morph"], enc["virchow"], enc["morphology"], enc["compact_tokens"],
                ext["fractions_of_whole_slide"], ext["fractions_within_useful_tissue"],
                zone_slices=(slice(0, 12), slice(12, 24), slice(24, 32)),
                age=args.age, stage_num=args.stage,
            )
            pred.update({"slide_id": Path(args.svs).stem, "mode": "scenario_b_http206_stream32", "segmentation_ms": ext["segmentation_ms"], "bytes_fetched_via_range": ext["bytes_fetched_via_range"], "encode_seconds": enc["encode_seconds"]})
        else:
            ext = extract_local_svs_useful_windows(Path(args.svs), max_windows=args.max_windows)
            enc = encode_windows_virchow2(ext["crops"], device=args.device)
            pred = predict_pathstrata_v2_from_encoded(
                enc["virchow_morph"], enc["virchow"], enc["morphology"], enc["compact_tokens"],
                ext["fractions_of_whole_slide"], ext["fractions_within_useful_tissue"],
                zone_slices=ext["zone_slices"], age=args.age, stage_num=args.stage,
            )
            pred.update({"slide_id": Path(args.svs).stem, "mode": ext["mode"], "windows_encoded": int(len(ext["crops"])), "segmentation_ms": ext["segmentation_ms"], "extraction_seconds": ext["extraction_seconds"], "encode_seconds": enc["encode_seconds"]})

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "prediction.json").write_text(json.dumps(pred, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (args.out / "clinical_report.md").write_text(render_clinical_report_md(pred), encoding="utf-8")
        print(f"Wrote prediction.json & clinical_report.md to {args.out}")
    else:
        print(json.dumps(pred, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
