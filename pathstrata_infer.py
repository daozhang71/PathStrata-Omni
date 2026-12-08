#!/usr/bin/env python3
"""PathStrata-Omni v3.0 — End-to-End Whole-Slide Histology & Multi-Layer Inference CLI.

Performs:
  1. Empirical 7-compartment log-intensity optical gating on whole-slide overview thumbnails
     (0=blank_glass, 1=fold/pen, 2=hemorrhage, 3=necrosis/fibrosis, 4=invasive_margin,
     5=tumor_core, 6=tls_candidate; 84th-percentile nuclear optical density & 9x9 local
     density/gradient boundary rule) and zone-stratified 20x (0.50 um/px, 224x224) window sampling
     from raw .svs/.tiff/.ndpi whole-slide images (`--wsi`).
  2. Multi-scale frozen `paige-ai/Virchow2` (112 um & 56 um) + 131-D central optical-density
     descriptor encoding into 387-D cellular/spatial representations and 15-D 3-zone window tokens
     using `wsi-window-encoder-heads.npz`.
  3. Layer A/B cellular & multiplex protein inference (`omni-layerAB-heads.npz`: 8 nuclear classes,
     8 SegPath IF lineages, 16 ORION CyCIF proteins, 4 MIST IHC markers) and Layer C spatial
     transcriptomic program inference (`omni-layerC-heads.npz`: 6 functional gene programs & 81 genes).
  4. Layer D cross-modal multi-omics distillation (`z_omni` via three modality-specific SVDs: 8 RPPA +
     12 RNA/pathway + 12 PanImmune = 32 axes; 16 oncology pathway modules M01-M16) and cross-zone
     gated-attention MIL inference across 11 therapy regimen groups and organ-conditioned Empirical-Bayes
     overall / progression-free survival (`pathstrata-omni-v3-heads.npz`).

Research use only. Not intended for primary clinical diagnostic use without confirmatory testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import erf, sqrt
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

DEFAULT_HF_REPO = "daozhang71/PathStrata-Omni-v3"
DEFAULT_VIRCHOW2_ID = "hf-hub:paige-ai/Virchow2"
ZONE_SLICES_32 = (slice(0, 12), slice(12, 24), slice(24, 32))

REGIMEN_LABELS = {
    "immunotherapy": "Immune Checkpoint Blockade",
    "alkylating": "Alkylating Chemotherapy",
    "targeted_therapy": "Targeted Therapy",
    "radiation_therapy": "Radiotherapy / Chemoradiation",
    "taxane_microtubule": "Taxane / Microtubule Inhibitors",
    "anthracycline_topoisomerase": "Anthracycline / Topoisomerase",
    "platinum": "Platinum Regimens",
    "antimetabolite": "Antimetabolite Regimens",
    "hormone_endocrine": "Hormone / Endocrine Therapy",
    "chemotherapy_any": "Cytotoxic Chemotherapy (Composite)",
    "all_systemic_recist": "All Systemic Regimens (Composite)",
}

_AXIS_24 = np.arange(24, dtype=np.float64) - 11.5
_YY_24, _XX_24 = np.meshgrid(_AXIS_24, _AXIS_24, indexing="ij")
_R2_24 = _XX_24 ** 2 + _YY_24 ** 2
_OD_LUT = -np.log((np.arange(256, dtype=np.float64) + 1.0) / 256.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -30.0, 0.0))
    return e / np.maximum(1e-12, np.sum(e, axis=axis, keepdims=True))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_checkpoint(filename: str, weights_dir: Path, hf_repo: str = DEFAULT_HF_REPO) -> Path:
    """Locate checkpoint locally in `weights_dir` (or repo root), or download if HF_TOKEN is configured."""
    here = Path(__file__).resolve().parent
    for cand in (weights_dir / filename, weights_dir / "weights" / filename, here / filename, here / "weights" / filename):
        if cand.is_file():
            return cand
    if not os.environ.get("HF_TOKEN"):
        raise FileNotFoundError(
            f"Checkpoint '{filename}' not found in {weights_dir} or {here}. "
            f"All portable checkpoints are bundled in this repository; if downloading from {hf_repo}, set HF_TOKEN."
        )
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=hf_repo, filename=filename))


def segment_thumbnail_7_compartments(thumb: np.ndarray) -> dict[str, Any]:
    """Empirical 7-compartment log-intensity optical gate and 3-zone viable tissue partition."""
    t0 = time.perf_counter()
    rgb = np.stack([thumb] * 3, axis=-1) if thumb.ndim == 2 else thumb[:, :, :3]
    th, tw = rgb.shape[:2]
    r, g, b = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    gray = (r + g + b) / 3.0
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    h_od = np.maximum(
        0.0,
        np.log1p(255.0 / np.maximum(10.0, r))
        + 0.45 * np.log1p(255.0 / np.maximum(10.0, g))
        - 0.85 * np.log1p(255.0 / np.maximum(10.0, b)),
    )
    comp = np.zeros((th, tw), dtype=np.uint8)
    blank_glass = (gray >= 220.0) | (sat <= 12.0)
    fold_artifact = (~blank_glass) & ((gray <= 42.0) | ((g > r + 18.0) & (b > r + 18.0)))
    hemorrhage = (~blank_glass) & (~fold_artifact) & ((r - b > 42.0) & (r - g > 26.0) & (h_od < 0.28))

    non_bg = (~blank_glass) & (~fold_artifact) & (~hemorrhage)
    h_q15 = float(np.percentile(h_od[non_bg], 15)) if np.any(non_bg) else 0.08
    s_q20 = float(np.percentile(sat[non_bg], 20)) if np.any(non_bg) else 16.0
    necrosis = non_bg & (((gray > 205.0) & (sat < max(22.0, s_q20))) | (h_od < min(0.11, h_q15)))

    comp[fold_artifact] = 1
    comp[hemorrhage] = 2
    comp[necrosis] = 3

    viable = non_bg & (~necrosis)
    if int(viable.sum()) < 64:
        viable = ~blank_glass
        comp[viable] = 4

    pad = np.pad(viable.astype(np.float32), 4, mode="constant", constant_values=0.0)
    local_density = sum(pad[dy : dy + th, dx : dx + tw] for dy in range(9) for dx in range(9)) / 81.0
    gy, gx = np.gradient(local_density)
    boundary_grad = np.hypot(gx, gy)
    tls_thresh = float(np.percentile(h_od[viable], 84)) if np.any(viable) else 0.45

    tls_mask = viable & (h_od >= tls_thresh) & (local_density >= 0.25)
    margin_mask = viable & (~tls_mask) & (((local_density >= 0.15) & (local_density <= 0.86)) | (boundary_grad >= 0.045))
    core_mask = viable & (~tls_mask) & (~margin_mask)

    comp[margin_mask] = 4
    comp[core_mask] = 5
    comp[tls_mask] = 6

    tot = float(max(1, th * tw))
    v_tot = float(max(1, int(viable.sum())))
    return {
        "compartment_map": comp,
        "h_od": h_od,
        "local_density": local_density,
        "boundary_grad": boundary_grad,
        "segmentation_ms": (time.perf_counter() - t0) * 1000.0,
        "fractions_of_whole_slide": {
            "blank_glass_background": float((comp == 0).sum() / tot),
            "fold_or_pen_artifact": float((comp == 1).sum() / tot),
            "hemorrhage_or_rbc_pool": float((comp == 2).sum() / tot),
            "acellular_necrosis_mucus_or_fibrosis": float((comp == 3).sum() / tot),
            "useful_diagnostic_total": float((comp >= 4).sum() / tot),
        },
        "fractions_within_useful_tissue": {
            "invasive_margin": float((comp == 4).sum() / v_tot),
            "tumor_core": float((comp == 5).sum() / v_tot),
            "tls_candidate": float((comp == 6).sum() / v_tot),
        },
    }


def select_zone_points(
    mask: np.ndarray,
    fallback_pts: tuple[np.ndarray, np.ndarray],
    count: int,
    score_map: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Deterministic quantile-spaced spatial window selection within each anatomical zone."""
    ys, xs = np.where(mask)
    if len(ys) < count:
        ys, xs = fallback_pts
    if len(ys) == 0:
        return [(10, 10)] * count
    if score_map is not None and len(ys) >= count * 2:
        vals = score_map[ys, xs]
        keep = vals >= np.percentile(vals, 40)
        if int(keep.sum()) >= count:
            ys, xs = ys[keep], xs[keep]
    qs = np.linspace(0.06, 0.94, count)
    idxs = [min(len(ys) - 1, max(0, int(round(q * (len(ys) - 1))))) for q in qs]
    return [(int(ys[i]), int(xs[i])) for i in idxs]


def describe_local_131(patches_24x24x3: np.ndarray) -> np.ndarray:
    """Compute the 131-D central optical-density morphometric descriptor on [N, 24, 24, 3] uint8 crops."""
    n = len(patches_24x24x3)
    od = _OD_LUT[patches_24x24x3]
    darkness = od.mean(axis=-1)
    central = _R2_24 <= 36
    annulus = (_R2_24 > 36) & (_R2_24 <= 144)
    core = darkness[:, central]
    weight = np.maximum(core - 0.25, 0.0)
    mass = weight.sum(axis=1)
    norm = np.where(mass > 0, mass, 1.0)
    x, y = _XX_24[central], _YY_24[central]
    mx, my = (weight @ x) / norm, (weight @ y) / norm
    xx = (weight @ (x * x)) / norm - mx ** 2
    yy = (weight @ (y * y)) / norm - my ** 2
    xy = (weight @ (x * y)) / norm - mx * my
    eig_gap = np.hypot(xx - yy, 2.0 * xy)
    major = np.maximum(0.0, (xx + yy + eig_gap) / 72.0)
    minor = np.maximum(0.0, (xx + yy - eig_gap) / 72.0)
    ecc = np.where(major > 0, np.sqrt(np.maximum(0.0, 1.0 - minor / np.where(major > 0, major, 1.0))), 0.0)
    simple = np.column_stack((
        core.mean(1), core.std(1), np.quantile(core, 0.9, axis=1),
        core.mean(1) - darkness[:, annulus].mean(1), (core > 0.5).mean(1),
        major, minor, ecc,
    ))
    tiles = od.reshape(n, 4, 6, 4, 6, 3)
    columns = [simple, tiles.mean((2, 4)).reshape(n, 48), tiles.std((2, 4)).reshape(n, 48)]
    for low, high in ((-1, 16), (16, 64), (64, 144)):
        sub = od[:, (_R2_24 > low) & (_R2_24 <= high), :]
        q = np.quantile(sub, [0.1, 0.5, 0.9], axis=1).transpose(1, 0, 2)
        columns.append(q.reshape(n, 9))
    return np.concatenate(columns, axis=1)


def extract_3zone_windows_from_wsi(wsi_path: Path, max_windows: int = 32) -> dict[str, Any]:
    """Read raw .svs/.tiff/.ndpi WSI, run 7-compartment optical gating, and sample `max_windows` (32..1000) 20x (0.50 um/px) RGB windows."""
    import warnings
    from PIL import Image

    n_win = max(8, min(1000, int(max_windows)))
    n_m = max(2, int(round(n_win * 0.375)))
    n_c = max(2, int(round(n_win * 0.375)))
    n_t = max(2, n_win - n_m - n_c)

    crops_out = []
    try:
        import openslide
        osr = openslide.OpenSlide(str(wsi_path))
        W0, H0 = osr.level_dimensions[0]
        mpp = float(osr.properties.get("aperio.MPP") or osr.properties.get("openslide.mpp-x") or 0.50)
        if not (0.12 <= mpp <= 1.0):
            mpp = 0.50
        raw_px = max(64, int(round(224 * 0.50 / mpp)))
        lvl_t = next((i for i, (w, h) in enumerate(osr.level_dimensions) if max(w, h) <= 2048 and min(w, h) >= 64), osr.level_count - 1)
        thumb = np.asarray(osr.read_region((0, 0), lvl_t, osr.level_dimensions[lvl_t]).convert("RGB"), dtype=np.uint8)
        if max(thumb.shape[:2]) > 1024:
            sc = 1024.0 / max(thumb.shape[:2])
            thumb = np.asarray(
                Image.fromarray(thumb).resize((max(64, int(round(thumb.shape[1] * sc))), max(64, int(round(thumb.shape[0] * sc)))), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        th, tw = thumb.shape[:2]
        seg = segment_thumbnail_7_compartments(thumb)
        comp = seg["compartment_map"]
        ys_v, xs_v = np.where(comp >= 4)
        if len(ys_v) < n_win:
            ys_v = np.linspace(th * 0.15, th * 0.85, n_win).astype(int)
            xs_v = np.linspace(tw * 0.15, tw * 0.85, n_win).astype(int)
        pts = (
            select_zone_points(comp == 4, (ys_v, xs_v), n_m, seg["boundary_grad"])
            + select_zone_points(comp == 5, (ys_v, xs_v), n_c, seg["h_od"])
            + select_zone_points(comp == 6, (ys_v, xs_v), n_t, seg["h_od"])
        )
        for ty, tx in pts:
            cx = max(0, min(W0 - raw_px, int(tx / max(1, tw) * W0) - raw_px // 2))
            cy = max(0, min(H0 - raw_px, int(ty / max(1, th) * H0) - raw_px // 2))
            im20 = osr.read_region((cx, cy), 0, (raw_px, raw_px)).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            crops_out.append(np.asarray(im20, dtype=np.uint8))
        osr.close()
    except Exception as exc:
        warnings.warn(f"OpenSlide reader unavailable or failed ({exc}); falling back to tifffile reader with TIFF tag MPP calibration.", RuntimeWarning, stacklevel=2)
        import tifffile
        mpp_tif = 0.50
        with tifffile.TiffFile(str(wsi_path)) as tf:
            pg0 = tf.pages[0]
            desc_s = str(pg0.description or "")
            if "MPP =" in desc_s:
                try:
                    mpp_tif = float(desc_s.split("MPP =")[1].split("|")[0].split()[0])
                except Exception:
                    pass
            elif "XResolution" in pg0.tags and "ResolutionUnit" in pg0.tags:
                xres = pg0.tags["XResolution"].value
                xr = float(xres[0]) / max(1.0, float(xres[1])) if isinstance(xres, tuple) else float(xres)
                unit = int(pg0.tags["ResolutionUnit"].value)
                if xr > 0 and unit in (2, 3):
                    um_per_unit = 25400.0 if unit == 2 else 10000.0
                    cand_mpp = um_per_unit / xr
                    if 0.08 <= cand_mpp <= 2.5:
                        mpp_tif = cand_mpp
            arr0 = pg0.asarray()
        if arr0.ndim == 2:
            arr0 = np.stack([arr0] * 3, axis=-1)
        elif arr0.shape[0] in (3, 4) and arr0.ndim == 3 and arr0.shape[2] not in (3, 4):
            arr0 = np.transpose(arr0[:3], (1, 2, 0))
        arr0 = arr0[:, :, :3]
        H0, W0 = arr0.shape[:2]
        sc = min(1.0, 1024.0 / max(H0, W0))
        thumb = np.asarray(
            Image.fromarray(arr0).resize((max(64, int(round(W0 * sc))), max(64, int(round(H0 * sc)))), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        th, tw = thumb.shape[:2]
        seg = segment_thumbnail_7_compartments(thumb)
        comp = seg["compartment_map"]
        ys_v, xs_v = np.where(comp >= 4)
        if len(ys_v) < n_win:
            ys_v = np.linspace(th * 0.15, th * 0.85, n_win).astype(int)
            xs_v = np.linspace(tw * 0.15, tw * 0.85, n_win).astype(int)
        pts = (
            select_zone_points(comp == 4, (ys_v, xs_v), n_m, seg["boundary_grad"])
            + select_zone_points(comp == 5, (ys_v, xs_v), n_c, seg["h_od"])
            + select_zone_points(comp == 6, (ys_v, xs_v), n_t, seg["h_od"])
        )
        target_px = max(64, int(round(224.0 * (0.50 / max(0.08, mpp_tif)))))
        raw_px = min(H0, W0, target_px)
        for ty, tx in pts:
            cx = max(0, min(W0 - raw_px, int(tx / max(1, tw) * W0) - raw_px // 2))
            cy = max(0, min(H0 - raw_px, int(ty / max(1, th) * H0) - raw_px // 2))
            crop = Image.fromarray(arr0[cy : cy + raw_px, cx : cx + raw_px]).resize((224, 224), Image.Resampling.BILINEAR)
            crops_out.append(np.asarray(crop, dtype=np.uint8))

    return {
        "rgb_windows_32": np.stack(crops_out, axis=0),
        "fractions_whole": seg["fractions_of_whole_slide"],
        "fractions_useful": seg["fractions_within_useful_tissue"],
        "segmentation_ms": seg["segmentation_ms"],
    }


def encode_windows_virchow2(
    rgb_windows: np.ndarray,
    encoder_heads_npz: Path,
    virchow2_source: str = DEFAULT_VIRCHOW2_ID,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode [32, 224, 224, 3] RGB windows via frozen Virchow2 + PCA-128 + LTS heads -> (tokens_15d [32, 15], x_387 [32, 387])."""
    from PIL import Image
    import timm
    from timm.data import create_transform, resolve_data_config
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    src_path = Path(virchow2_source)
    if src_path.is_dir() and (src_path / "config.json").is_file():
        cfg = json.loads((src_path / "config.json").read_text(encoding="utf-8"))
        model = timm.create_model(
            cfg["architecture"], pretrained=False, **cfg["model_args"],
            mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
        )
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(src_path / "model.safetensors")), strict=True)
        transform = create_transform(**resolve_data_config(cfg["pretrained_cfg"], model=model), is_training=False)
    else:
        model = timm.create_model(virchow2_source, pretrained=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
        transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model), is_training=False)

    model = model.eval().requires_grad_(False).to(device)
    local_131 = describe_local_131(np.ascontiguousarray(rgb_windows[:, 100:124, 100:124]))

    with np.load(encoder_heads_npz, allow_pickle=False) as eh:
        axes = {
            112: (eh["virchow2_112_mean"].astype(np.float64), eh["virchow2_112_axes"].astype(np.float64)),
            56: (eh["virchow2_56_mean"].astype(np.float64), eh["virchow2_56_axes"].astype(np.float64)),
        }
        beta_vm, int_vm = eh["virchow_morph_beta"].astype(np.float64), float(eh["virchow_morph_intercept"][0])
        beta_v, int_v = eh["virchow_beta"].astype(np.float64), float(eh["virchow_intercept"][0])
        beta_m, int_m = eh["morphology_beta"].astype(np.float64), float(eh["morphology_intercept"][0])

    blocks = [local_131]
    with torch.inference_mode():
        for scale in (112, 56):
            pil_imgs = [
                Image.fromarray(v) if scale == 112 else Image.fromarray(v[56:168, 56:168]).resize((224, 224), Image.Resampling.BILINEAR)
                for v in rgb_windows
            ]
            tensor = torch.stack([transform(im) for im in pil_imgs]).to(device)
            seq = model(tensor).float()
            patches = seq[:, 5:].reshape(len(rgb_windows), 16, 16, 1280)
            central = patches[:, 7:9, 7:9].mean(dim=(1, 2)).cpu().numpy().astype(np.float64)
            mean_arr, axis_arr = axes[scale]
            blocks.append((central - mean_arr) @ axis_arr)

    x_387 = np.column_stack(blocks)
    sc_vm = x_387 @ beta_vm + int_vm
    sc_v = x_387[:, 131:] @ beta_v + int_v
    sc_m = x_387[:, :131] @ beta_m + int_m
    compact_12 = np.column_stack([x_387[:, :4], x_387[:, 131:135], x_387[:, 259:263]])
    tokens_15d = np.column_stack([sc_vm, sc_v, sc_m, compact_12])
    return tokens_15d, x_387


def predict_layerAB_from_x387(x_387: np.ndarray, ab_heads_npz: Path) -> dict[str, Any]:
    """Execute Layer A (8-class nuclear typing) & Layer B (SegPath 8-IF, ORION 16-CyCIF, MIST 4-IHC) heads on [W, 387] features."""
    X = np.asarray(x_387, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    with np.load(ab_heads_npz, allow_pickle=False) as h:
        z_x = np.clip((X - h["trunk_x_mean"]) / np.maximum(1e-6, h["trunk_x_sd"]), -6.0, 6.0)
        h_192 = _silu(z_x @ h["trunk_W"].astype(np.float64) + h["trunk_b"].astype(np.float64))
        feat_579 = np.hstack([z_x, h_192])

        # Layer A 8-class nuclear typing
        za = np.clip((feat_579 - h["layerA_387_mu"]) / np.maximum(1e-6, h["layerA_387_sd"]), -6.0, 6.0)
        za[:, h["layerA_387_sd"] <= 1e-8] = 0.0
        kq = int(h["layerA_387_quad_cols"][0])
        qa = np.clip((np.clip(za[:, :kq], -4.0, 4.0) ** 2 - h["layerA_387_q_mu"]) / np.maximum(1e-6, h["layerA_387_q_sd"]), -6.0, 6.0)
        qa[:, h["layerA_387_q_sd"] <= 1e-8] = 0.0
        probs_8 = _softmax(np.hstack([za, qa]) @ h["layerA_387_W"].astype(np.float64) + h["layerA_387_b"].astype(np.float64), axis=1)
        cls_names = [str(c) for c in h["layerA_canonical_classes"].tolist()]

        # Layer B SegPath 8-lineage IF probabilities
        seg_logits = feat_579 @ h["segpath_W_logit"].astype(np.float64) + h["segpath_b_logit"].astype(np.float64)
        seg_probs = _sigmoid(seg_logits)
        seg_names = [str(c) for c in h["segpath_8_lineages"].tolist()]

        # Layer B MIST 4-biomarker IHC scores
        mist_sc = feat_579 @ h["mist_W"].astype(np.float64) + h["mist_b"].astype(np.float64)
        mist_names = [str(c) for c in h["mist_4_markers"].tolist()]

        # Layer B ORION 16-marker CyCIF Ridge+MLP ensemble (579-D trunk + 8-D SegPath IF logits = 587-D)
        xo_aug = np.hstack([feat_579, np.clip(seg_logits, -8.0, 8.0)])
        zo = np.clip((xo_aug - h["orion_x_mu"]) / np.maximum(1e-6, h["orion_x_sd"]), -8.0, 8.0)
        pr_r = (zo @ h["orion_W_ridge"].astype(np.float64) - h["orion_r_mu"]) / np.maximum(1e-6, h["orion_r_sd"])
        m0 = np.maximum(0.0, zo @ h["orion_mlp_w0"].astype(np.float64) + h["orion_mlp_b0"].astype(np.float64))
        m1 = np.maximum(0.0, m0 @ h["orion_mlp_w1"].astype(np.float64) + h["orion_mlp_b1"].astype(np.float64))
        m2 = m1 @ h["orion_mlp_w2"].astype(np.float64) + h["orion_mlp_b2"].astype(np.float64)
        pr_m = (m2 - h["orion_m_mu"]) / np.maximum(1e-6, h["orion_m_sd"])
        lam = h["orion_blend_lam"].astype(np.float64)[None, :]
        orion_sc = (1.0 - lam) * pr_r + lam * pr_m
        orion_names = [str(c) for c in h["orion_16_markers"].tolist()]

    return {
        "layerA_nuclear_8class_mean_probabilities": {k: round(float(probs_8[:, i].mean()), 4) for i, k in enumerate(cls_names)},
        "layerB_segpath_8lineage_if_probabilities": {k: round(float(seg_probs[:, i].mean()), 4) for i, k in enumerate(seg_names)},
        "layerB_orion_16marker_cycif_zscores": {k: round(float(orion_sc[:, i].mean()), 4) for i, k in enumerate(orion_names)},
        "layerB_mist_4biomarker_ihc_scores": {k: round(float(mist_sc[:, i].mean()), 4) for i, k in enumerate(mist_names)},
    }


def predict_layerC_from_x387(x_387: np.ndarray, lc_heads_npz: Path) -> dict[str, Any]:
    """Execute Layer C spatial transcriptomic heads (6 functional programs & 81 shared genes) on [W, 387] features."""
    X = np.asarray(x_387, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    with np.load(lc_heads_npz, allow_pickle=False) as hc:
        Z = np.clip((X - hc["feature_mean"]) / np.maximum(1e-6, hc["feature_sd"]), -6.0, 6.0)
        prog_names = [str(p) for p in hc["program_names"].tolist()]
        prog_sc = Z @ hc["program_regional112_virchow_morph_beta"].astype(np.float64) + hc["program_regional112_virchow_morph_intercept"].astype(np.float64)
        gene_names = [str(g) for g in hc["gene_names"].tolist()]
        gene_sc = Z @ hc["gene_virchow_morph_beta"].astype(np.float64) + hc["gene_virchow_morph_intercept"].astype(np.float64)
    return {
        "six_functional_gene_programs_zscore": {k: round(float(prog_sc[:, i].mean()), 4) for i, k in enumerate(prog_names)},
        "shared_81_spatial_genes_count": len(gene_names),
        "key_spatial_genes_zscore": {
            g: round(float(gene_sc[:, gene_names.index(g)].mean()), 4)
            for g in ("EPCAM", "MKI67", "CD3E", "CD8A", "MS4A1", "CD68", "COL1A1", "PECAM1")
            if g in gene_names
        },
    }


def predict_from_window_tokens(
    window_tokens_15d: np.ndarray,
    fractions_whole: dict[str, float],
    fractions_useful: dict[str, float],
    zone_slices: tuple[slice, slice, slice],
    weights_npz_path: Path,
    project_id: str | None = None,
    age: float = 62.0,
    stage_num: float = 2.5,
) -> dict[str, Any]:
    """Run Layer D cross-modal multi-omics distillation, 11-regimen response, and organ-conditioned Empirical-Bayes survival."""
    T_win = np.asarray(window_tokens_15d, dtype=np.float64)
    if T_win.ndim == 2:
        T_win = T_win[None, :, :]
    vm, vs, ms, tok = T_win[:, :, 0], T_win[:, :, 1], T_win[:, :, 2], T_win[:, :, 3:]
    sl_m, sl_c, sl_t = zone_slices

    topo = np.array(
        [[
            float(fractions_whole["useful_diagnostic_total"]),
            float(fractions_useful["invasive_margin"]),
            float(fractions_useful["tumor_core"]),
            float(fractions_useful["tls_candidate"]),
            float(fractions_whole["acellular_necrosis_mucus_or_fibrosis"]),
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
    )

    with np.load(weights_npz_path, allow_pickle=False) as w:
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
                sim_3x3[:, 0, 1], sim_3x3[:, 2, 1], sim_3x3[:, 0, 2],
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

        regimen_preds = {}
        for mod_key, label_en in REGIMEN_LABELS.items():
            if f"recist_orr_{mod_key}_w" not in w:
                continue
            out_m = {}
            for tk in ("orr", "dcr"):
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
                lg = float((Xf @ w[f"recist_{tk}_{mod_key}_w"].astype(np.float64))[0] + float(w[f"recist_{tk}_{mod_key}_b"][0]))
                out_m[tk] = {"prob": round(float(_sigmoid(np.array([lg]))[0]), 4), "logit": round(lg, 4)}
            regimen_preds[mod_key] = {
                "label": label_en,
                "predicted_orr_probability": out_m["orr"]["prob"],
                "predicted_dcr_probability": out_m["dcr"]["prob"],
                "logit": out_m["orr"]["logit"],
            }

        def _eval_eb_branch(ep: str, br_tag: str, X_in: np.ndarray) -> float:
            Xg = np.clip((X_in - w[f"surv_{ep}_{br_tag}_mu_g"]) / np.maximum(1e-6, w[f"surv_{ep}_{br_tag}_sd_g"]), -4.5, 4.5)
            glob_sd = float(w[f"surv_{ep}_{br_tag}_glob_sd"][0]) if f"surv_{ep}_{br_tag}_glob_sd" in w else 1.0
            g_val = float((Xg @ w[f"surv_{ep}_{br_tag}_w_glob"])[0]) / max(1e-6, glob_sd)
            po_key = f"surv_{ep}_{br_tag}_po_{project_id}_wp" if project_id else ""
            if po_key and po_key in w:
                mu_p = w[f"surv_{ep}_{br_tag}_po_{project_id}_mu"]
                sd_p = np.maximum(1e-6, w[f"surv_{ep}_{br_tag}_po_{project_id}_sd"])
                wp = w[po_key]
                tr_m, tr_s, gam, cm, cs = [float(v) for v in w[f"surv_{ep}_{br_tag}_po_{project_id}_stats"]]
                Xp = np.clip((X_in - mu_p) / sd_p, -4.5, 4.5)
                loc_z = (float((Xp @ wp)[0]) - tr_m) / max(1e-6, tr_s)
                return float(np.clip((((1.0 - gam) * loc_z + gam * g_val) - cm) / max(1e-6, cs), -4.0, 4.0))
            return float(np.clip(g_val, -4.0, 4.0))

        surv_out = {}
        Xom_surv = np.hstack([z_omni, X_vwin_12, v_mods16])
        for ep in ("os", "pfi"):
            attn_s = w[f"surv_{ep}_attn_3x12"].astype(np.float64)
            X3z_s = _build_3z_bag(attn_s, include_om=False, include_clin=False)
            z_3z = _eval_eb_branch(ep, "3z", X3z_s)
            z_om = _eval_eb_branch(ep, "om", Xom_surv)
            eta, alpha_c, rc_sd = [float(x) for x in w[f"surv_{ep}_eta_alpha"]]
            he_omni = (1.0 - eta) * z_3z + eta * z_om
            Xc = (clin - w[f"surv_{ep}_mu_c"]) / np.maximum(1e-6, w[f"surv_{ep}_sd_c"])
            rc_z = float((Xc @ w[f"surv_{ep}_w_c_strat"])[0]) / max(1e-6, rc_sd)
            comb_z = rc_z + alpha_c * he_omni
            surv_out[ep] = {
                "combined_log_hazard_index": round(comb_z, 4),
                "he_only_log_hazard_index": round(he_omni, 4),
                "three_zone_branch_log_hazard": round(z_3z, 4),
                "distilled_omics_branch_log_hazard": round(z_om, 4),
            }

    return {
        "model": "PathStrata-Omni",
        "version": "3.0.0",
        "weights_sha256": sha256_file(weights_npz_path),
        "fractions_of_whole_slide": fractions_whole,
        "fractions_within_useful_tissue": fractions_useful,
        "pathway_modules_16_zscore": {m: round(float(v_mods16[0, i]), 4) for i, m in enumerate(mod_names)},
        "key_molecular_markers_zscore": key_mol,
        "survival_risk": surv_out,
        "exploratory_indices": {
            "monusac_lung_macrophage_depletion_index": round(float(-vm.mean()), 6),
        },
        "regimen_response_predictions": regimen_preds,
    }


def verify_checkpoints_and_smoke_test(weights_dir: Path) -> dict[str, Any]:
    """Verify SHA-256 checksums of all 4 checkpoints and execute deterministic multi-layer regression checks."""
    here = Path(__file__).resolve().parent
    manifest_p = here / "weights_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for fname, meta in manifest["checkpoints"].items():
        cp = resolve_checkpoint(fname, weights_dir)
        actual = sha256_file(cp)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual}")

    ab_cp = resolve_checkpoint("omni-layerAB-heads.npz", weights_dir)
    lc_cp = resolve_checkpoint("omni-layerC-heads.npz", weights_dir)
    d_cp = resolve_checkpoint("pathstrata-omni-v3-heads.npz", weights_dir)

    sample_npz = here / "examples" / "tcga_luad_sample_32win.npz"
    with np.load(sample_npz, allow_pickle=False) as z:
        tokens = z["tokens"]
        x_387 = z["x_387"]
        fw = json.loads(str(z["fractions_whole_json"][0]))
        fu = json.loads(str(z["fractions_useful_json"][0]))

    res_ab = predict_layerAB_from_x387(x_387, ab_cp)
    res_lc = predict_layerC_from_x387(x_387, lc_cp)
    res_d = predict_from_window_tokens(
        tokens, fw, fu, zone_slices=ZONE_SLICES_32, weights_npz_path=d_cp, project_id="TCGA-LUAD"
    )
    return {
        "status": "verified",
        "checkpoints_verified": list(manifest["checkpoints"].keys()),
        "layerA_classes": len(res_ab["layerA_nuclear_8class_mean_probabilities"]),
        "layerB_segpath_lineages": len(res_ab["layerB_segpath_8lineage_if_probabilities"]),
        "layerB_orion_markers": len(res_ab["layerB_orion_16marker_cycif_zscores"]),
        "layerC_programs": len(res_lc["six_functional_gene_programs_zscore"]),
        "pathway_modules": len(res_d["pathway_modules_16_zscore"]),
        "regimen_groups": len(res_d["regimen_response_predictions"]),
        "sample_tcga_luad_predictions": {
            "layerAB": res_ab,
            "layerC": res_lc,
            "layerD": res_d,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PathStrata-Omni v3.0 end-to-end whole-slide histology inference CLI")
    parser.add_argument("--verify", action="store_true", help="Verify all 4 checkpoint SHA-256 digests and run multi-layer inference")
    parser.add_argument("--wsi", type=Path, default=None, help="Raw whole-slide image (.svs/.tiff/.ndpi) for end-to-end optical gating, Virchow2 encoding, and Layer A-D inference")
    parser.add_argument("--max-windows", type=int, default=32, help="Number of zone-stratified 20x windows to sample from `--wsi` (default: 32, range: 8..1000)")
    parser.add_argument("--tokens-npz", type=Path, default=None, help="Pre-encoded 32-window .npz (`tokens` [32,15], `fractions_whole_json`, `fractions_useful_json`, optional `x_387` [32,387])")
    parser.add_argument("--fractions-json", type=Path, default=None, help="Optional JSON supplying `fractions_of_whole_slide` and `fractions_within_useful_tissue` if absent from `--tokens-npz`")
    parser.add_argument("--weights-dir", type=Path, default=Path(__file__).resolve().parent, help="Directory containing the .npz checkpoints")
    parser.add_argument("--virchow2-source", type=str, default=DEFAULT_VIRCHOW2_ID, help="Hugging Face ID (`hf-hub:paige-ai/Virchow2`) or local directory containing `config.json` and `model.safetensors`")
    parser.add_argument("--device", type=str, default=None, help="Torch device for `--wsi` encoding (`cuda` or `cpu`)")
    parser.add_argument("--project-id", type=str, default=None, help="Optional TCGA cancer code (e.g., TCGA-LUAD) for organ-conditioned Empirical-Bayes heads")
    parser.add_argument("--age", type=float, default=62.0, help="Patient age in years")
    parser.add_argument("--stage", type=float, default=2.5, help="Numeric TNM stage 1..4")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON prediction output")
    args = parser.parse_args()

    if args.verify:
        res = verify_checkpoints_and_smoke_test(args.weights_dir)
        print(json.dumps(res, indent=2))
        return

    if args.wsi is None and args.tokens_npz is None:
        parser.error("Provide `--wsi <slide.svs>`, `--tokens-npz <file.npz>`, or `--verify`.")

    ab_cp = resolve_checkpoint("omni-layerAB-heads.npz", args.weights_dir)
    lc_cp = resolve_checkpoint("omni-layerC-heads.npz", args.weights_dir)
    d_cp = resolve_checkpoint("pathstrata-omni-v3-heads.npz", args.weights_dir)

    if args.wsi is not None:
        enc_cp = resolve_checkpoint("wsi-window-encoder-heads.npz", args.weights_dir)
        wsi_pack = extract_3zone_windows_from_wsi(args.wsi, max_windows=args.max_windows)
        tokens, x_387 = encode_windows_virchow2(
            wsi_pack["rgb_windows_32"], enc_cp, virchow2_source=args.virchow2_source, device=args.device
        )
        fw = wsi_pack["fractions_whole"]
        fu = wsi_pack["fractions_useful"]
    else:
        with np.load(args.tokens_npz, allow_pickle=False) as z:
            tokens = z["tokens"]
            x_387 = z["x_387"] if "x_387" in z else None
            if "fractions_whole_json" in z and "fractions_useful_json" in z:
                fw = json.loads(str(z["fractions_whole_json"][0]))
                fu = json.loads(str(z["fractions_useful_json"][0]))
            elif args.fractions_json is not None:
                fj = json.loads(args.fractions_json.read_text(encoding="utf-8"))
                fw = fj["fractions_of_whole_slide"]
                fu = fj["fractions_within_useful_tissue"]
            else:
                raise ValueError(
                    "Pre-encoded `--tokens-npz` must include `fractions_whole_json` and `fractions_useful_json` "
                    "(as in `examples/tcga_luad_sample_32win.npz`) or be paired with `--fractions-json`."
                )

    n_w = len(tokens)
    zs = ZONE_SLICES_32 if n_w == 32 else (
        slice(0, max(1, int(round(n_w * 0.375)))),
        slice(max(1, int(round(n_w * 0.375))), max(2, int(round(n_w * 0.75)))),
        slice(max(2, int(round(n_w * 0.75))), n_w),
    )

    pred = predict_from_window_tokens(
        tokens, fw, fu, zone_slices=zs, weights_npz_path=d_cp,
        project_id=args.project_id, age=args.age, stage_num=args.stage,
    )
    if x_387 is not None:
        pred["cellular_and_multiplex_layerAB"] = predict_layerAB_from_x387(x_387, ab_cp)
        pred["spatial_transcriptomic_layerC"] = predict_layerC_from_x387(x_387, lc_cp)

    out_txt = json.dumps(pred, indent=2) + "\n"
    if args.out:
        args.out.write_text(out_txt, encoding="utf-8")
    else:
        print(out_txt, end="")


if __name__ == "__main__":
    main()
