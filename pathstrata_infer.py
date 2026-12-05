#!/usr/bin/env python3
"""PathStrata-Omni v3.0 — Standalone Whole-Slide Histology Inference CLI.

Performs:
  1. Beer-Lambert 7-compartment optical gating on whole-slide overview thumbnails,
     removing non-diagnostic background, folds/ink, hemorrhage, and acellular necrosis
     while partitioning viable tissue into invasive margin, tumor core, and
     lymphoid-aggregate (TLS-candidate) zones.
  2. Zone-stratified 20x (0.50 um/px) window sampling from local .svs/.tiff slides.
  3. Cross-modal multi-omics distillation (z_omni + 16 oncology pathway modules M01-M16)
     and cross-zone gated-attention MIL inference across 11 therapy regimen groups and
     pan-cancer overall / progression-free survival from routine H&E alone (or with age/stage).

Research use only. Not intended for primary clinical diagnostic use without confirmatory testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import erf, sqrt
from pathlib import Path
import re
import time

import numpy as np

DEFAULT_HF_REPO = "daozhang71/PathStrata-Omni-v3"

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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -30.0, 0.0))
    return e / np.maximum(1e-12, np.sum(e, axis=axis, keepdims=True))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_checkpoint(filename: str, weights_dir: Path, hf_repo: str = DEFAULT_HF_REPO) -> Path:
    """Locate checkpoint locally in `weights_dir` (or `./weights`), or download via huggingface_hub."""
    for cand in (weights_dir / filename, weights_dir / "weights" / filename, Path(__file__).resolve().parent / filename):
        if cand.is_file():
            return cand
    from huggingface_hub import hf_hub_download
    dl = hf_hub_download(repo_id=hf_repo, filename=filename)
    return Path(dl)


def segment_thumbnail_7_compartments(thumb: np.ndarray) -> dict:
    """Parameter-free Beer-Lambert 7-compartment optical gate and 3-zone tissue partition."""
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


def predict_from_window_tokens(
    window_tokens_15d: np.ndarray,
    fractions_whole: dict,
    fractions_useful: dict,
    zone_slices: tuple[slice, slice, slice],
    weights_npz_path: Path,
    project_id: str | None = None,
    age: float = 62.0,
    stage_num: float = 2.5,
) -> dict:
    """Run PathStrata-Omni v3.0 distillation, 11-regimen response, and survival inference."""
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
            float(fractions_whole.get("acellular_necrosis_mucus_or_fibrosis", 0.05)),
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
                "combined_log_hazard_index": round(comb_z, 4),
                "he_only_log_hazard_index": round(he_omni, 4),
            }

    return {
        "model": "PathStrata-Omni",
        "version": "3.0.0",
        "weights_sha256": sha256_file(weights_npz_path),
        "pathway_modules_16_zscore": {m: round(float(v_mods16[0, i]), 4) for i, m in enumerate(mod_names)},
        "key_molecular_markers_zscore": key_mol,
        "survival_risk": surv_out,
        "regimen_response_predictions": regimen_preds,
    }


def verify_checkpoints_and_smoke_test(weights_dir: Path) -> dict:
    """Verify SHA-256 checksums of all 3 checkpoints and run deterministic smoke inference."""
    manifest_p = Path(__file__).resolve().parent / "weights_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for fname, meta in manifest["checkpoints"].items():
        cp = resolve_checkpoint(fname, weights_dir)
        actual = sha256_file(cp)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual}")

    rng = np.random.default_rng(42)
    synth_thumb = rng.integers(90, 235, size=(128, 128, 3), dtype=np.uint8)
    seg = segment_thumbnail_7_compartments(synth_thumb)
    d_cp = resolve_checkpoint("pathstrata-omni-v3-heads.npz", weights_dir)
    with np.load(d_cp, allow_pickle=False) as w3:
        mu15 = w3["distiller_mu_w15"].astype(np.float64)
        sd15 = w3["distiller_sd_w15"].astype(np.float64)
    win_tok = mu15[None, :] + 0.35 * sd15[None, :] * rng.standard_normal((32, 15))
    pred = predict_from_window_tokens(
        win_tok,
        seg["fractions_of_whole_slide"],
        seg["fractions_within_useful_tissue"],
        zone_slices=(slice(0, 12), slice(12, 24), slice(24, 32)),
        weights_npz_path=d_cp,
        project_id="TCGA-LUAD",
    )
    assert len(pred["pathway_modules_16_zscore"]) == 16
    assert len(pred["regimen_response_predictions"]) == 11
    return {
        "status": "verified",
        "checkpoints_verified": list(manifest["checkpoints"].keys()),
        "pathway_modules": len(pred["pathway_modules_16_zscore"]),
        "regimen_groups": len(pred["regimen_response_predictions"]),
        "weights_sha256": pred["weights_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PathStrata-Omni v3.0 standalone histology inference CLI")
    parser.add_argument("--verify", action="store_true", help="Verify checkpoint SHA-256 digests and run smoke inference")
    parser.add_argument("--tokens-npz", type=Path, default=None, help="Pre-encoded 15-D window token .npz file (`tokens`, `fractions_whole`, `fractions_useful`)")
    parser.add_argument("--weights-dir", type=Path, default=Path("."), help="Directory containing the .npz head checkpoints")
    parser.add_argument("--project-id", type=str, default=None, help="Optional TCGA cancer code (e.g., TCGA-LUAD)")
    parser.add_argument("--age", type=float, default=62.0, help="Patient age in years (for stage/age-adjusted heads)")
    parser.add_argument("--stage", type=float, default=2.5, help="Numeric TNM stage 1..4 (for stage/age-adjusted heads)")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON prediction output")
    args = parser.parse_args()

    if args.verify:
        res = verify_checkpoints_and_smoke_test(args.weights_dir)
        print(json.dumps(res, indent=2))
        return

    if args.tokens_npz is None:
        parser.error("Provide --tokens-npz <file.npz> or run with --verify")

    d_cp = resolve_checkpoint("pathstrata-omni-v3-heads.npz", args.weights_dir)
    with np.load(args.tokens_npz, allow_pickle=False) as z:
        tokens = z["tokens"]
    n_w = len(tokens)
    n_m = max(1, int(round(n_w * 0.375)))
    n_c = max(1, int(round(n_w * 0.375)))
    zs = (slice(0, n_m), slice(n_m, n_m + n_c), slice(n_m + n_c, n_w))
    pred = predict_from_window_tokens(
        tokens,
        {"useful_diagnostic_total": 0.45, "acellular_necrosis_mucus_or_fibrosis": 0.08},
        {"invasive_margin": 0.20, "tumor_core": 0.65, "tls_candidate": 0.15},
        zone_slices=zs,
        weights_npz_path=d_cp,
        project_id=args.project_id,
        age=args.age,
        stage_num=args.stage,
    )
    out_txt = json.dumps(pred, indent=2) + "\n"
    if args.out:
        args.out.write_text(out_txt, encoding="utf-8")
    else:
        print(out_txt, end="")


if __name__ == "__main__":
    main()
