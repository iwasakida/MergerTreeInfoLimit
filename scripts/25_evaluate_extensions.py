#!/usr/bin/env python3
"""Comprehensive evaluation of all 4 MergerTreeInfoLimit extensions:
  Ext 1: Multi-redshift (0 <= z_obs <= 3) & unseen-redshift calibration (z=0.2, 1.5, 2.44)
  Ext 2: Both-galaxies wet/dry merger posterior & SFR / Z* / Color constraint ladder
  Ext 3: Information limit & single-observable (+Z, +Re, +Env, +Color) entropy reduction maps
  Ext 4: Zero-shot cross-simulation validation (CAMELS-SIMBA, CAMELS-Astrid, Illustris-1, TNG300-1)
         — merger-time 80% CI coverage, merger-time bias, and wet/dry probability calibration
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tree_gnn_v2 import ConditionalTreeGNNv2, OBS_LEVELS_V2

DERIVED_DIR = ROOT / "data" / "derived"
RESULTS_DIR = ROOT / "results" / "v2"
MODELS_DIR = RESULTS_DIR / "models"

N_POSTERIOR_SAMPLES = 64
MPB_NAMES = ["dlog_mstar", "f_gas", "log_ssfr", "log_zstar"]
# Total bound subhalo pair gas fraction threshold: f_gas_pair >= 0.90 (M_gas/M_* >= 9)
# separates gas-rich (wet, ~78% in TNG100-1) from gas-depleted (dry, ~22%) mergers.
WET_THRESH = 0.90


def crps_ensemble(samples: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    term1 = np.mean(np.abs(samples - y_true[:, None]), axis=1)
    s_sorted = np.sort(samples, axis=1)
    s_len = samples.shape[1]
    weights = 2 * np.arange(s_len) - s_len + 1
    term2 = np.sum(s_sorted * weights[None, :], axis=1) / (s_len * s_len)
    return term1 - term2


def compute_t50(dlog_mstar: np.ndarray, t_grid: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    thresh = np.log10(0.5)
    flat = dlog_mstar.reshape(-1, len(t_grid))
    vm_flat = np.broadcast_to(valid_mask, dlog_mstar.shape).reshape(-1, len(t_grid))
    out = np.zeros(flat.shape[0], dtype=np.float32)
    for i in range(flat.shape[0]):
        v_idx = np.where(vm_flat[i])[0]
        if len(v_idx) < 2:
            out[i] = 0.0
            continue
        vals = flat[i, v_idx]
        ts = t_grid[v_idx]
        below = np.where(vals <= thresh)[0]
        if len(below) == 0:
            out[i] = float(ts[-1])
        else:
            hi = int(below[0])
            if hi == 0:
                out[i] = 0.0
            else:
                lo = hi - 1
                y0, y1 = vals[lo], vals[hi]
                frac = (thresh - y0) / (y1 - y0) if y1 != y0 else 0.0
                out[i] = float(ts[lo] + np.clip(frac, 0.0, 1.0) * (ts[hi] - ts[lo]))
    return out.reshape(dlog_mstar.shape[:-1])


def binary_entropy_bits(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def bernoulli_kl_bits(p_post: np.ndarray, p_prior: np.ndarray) -> np.ndarray:
    p = np.clip(p_post, 1e-6, 1.0 - 1e-6)
    q = np.clip(p_prior, 1e-6, 1.0 - 1e-6)
    return p * np.log2(p / q) + (1.0 - p) * np.log2((1.0 - p) / (1.0 - q))


def sample_level_v2(
    level_name: str,
    meta_df: pd.DataFrame,
    t_grid: np.ndarray,
    device: torch.device,
    n_samples: int = N_POSTERIOR_SAMPLES,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    ckpt = torch.load(MODELS_DIR / f"{level_name}.pt", map_location=device, weights_only=False)
    obs_cols = ckpt["obs_cols"]
    model = ConditionalTreeGNNv2(
        obs_dim=len(obs_cols),
        hidden_dim=ckpt["hidden_dim"],
        n_gnn_layers=ckpt["n_gnn_layers"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    obs_raw = meta_df[obs_cols].to_numpy(dtype=np.float32)
    obs_norm = (obs_raw - ckpt["obs_mean"]) / ckpt["obs_std"]
    z_obs = meta_df["z_obs"].to_numpy(dtype=np.float32)
    age_obs = meta_df["age_obs_gyr"].to_numpy(dtype=np.float32)

    mpb_mean = torch.tensor(ckpt["mpb_mean"], dtype=torch.float32, device=device)
    mpb_std = torch.tensor(ckpt["mpb_std"], dtype=torch.float32, device=device)
    t_grid_t = torch.tensor(t_grid, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    out_mpb, out_nm, out_lmu, out_fgp = [], [], [], []
    bsz = 64
    for start in range(0, len(meta_df), bsz):
        ox = torch.tensor(obs_norm[start : start + bsz], dtype=torch.float32, device=device)
        zo = torch.tensor(z_obs[start : start + bsz], dtype=torch.float32, device=device)
        ao = torch.tensor(age_obs[start : start + bsz], dtype=torch.float32, device=device)
        res = model.sample_trees(ox, zo, ao, t_grid_t, mpb_mean, mpb_std, n_samples=n_samples)
        out_mpb.append(res["mpb_features"].cpu().numpy())
        out_nm.append(res["n_mergers"].cpu().numpy())
        out_lmu.append(res["merger_log_mu"].cpu().numpy())
        out_fgp.append(res["merger_fgas_pair"].cpu().numpy())

    return {
        "mpb_features": np.concatenate(out_mpb, axis=0),
        "n_mergers": np.concatenate(out_nm, axis=0),
        "merger_log_mu": np.concatenate(out_lmu, axis=0),
        "merger_fgas_pair": np.concatenate(out_fgp, axis=0),
    }


def extract_window_event(
    n_mergers: np.ndarray,
    log_mu: np.ndarray,
    fgas_pair: np.ndarray,
    k_start: int,
    k_end: int,
    mu_lo: float,
    mu_hi: float,
    branch_type: str = "all",
) -> np.ndarray:
    """Boolean event mask for mergers in step range [k_start, k_end] and mu in [mu_lo, mu_hi)."""
    sl_nm = n_mergers[..., k_start : k_end + 1]
    sl_lmu = log_mu[..., k_start : k_end + 1, :]
    sl_fg = fgas_pair[..., k_start : k_end + 1, :]
    slot_idx = np.arange(sl_lmu.shape[-1])
    present = sl_nm[..., None] > slot_idx

    lo_l = np.log10(mu_lo) - 1e-5
    hi_l = np.log10(mu_hi) + (1e-3 if mu_hi >= 1.0 else -1e-5)
    cond = present & (sl_lmu >= lo_l) & (sl_lmu <= hi_l)
    if branch_type == "wet":
        cond = cond & (sl_fg >= WET_THRESH)
    elif branch_type == "dry":
        cond = cond & (sl_fg < WET_THRESH)
    return np.any(cond, axis=(-2, -1))


def most_recent_merger_time_and_wet(
    n_mergers: np.ndarray,
    log_mu: np.ndarray,
    fgas_pair: np.ndarray,
    valid_mask: np.ndarray,
    t_grid: np.ndarray,
    mu_lo: float,
    mu_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For array shape (..., K) & (..., K, 2), return:
      has_merger: (...) bool
      t_merge: (...) float (midpoint of earliest/most-recent step k with merger, NaN if none)
      is_wet: (...) bool (whether the most-recent matching merger has f_gas_pair >= WET_THRESH)
    """
    lead_shape = n_mergers.shape[:-1]
    k_len = n_mergers.shape[-1]
    nm_f = n_mergers.reshape(-1, k_len)
    lmu_f = log_mu.reshape(-1, k_len, log_mu.shape[-1])
    fg_f = fgas_pair.reshape(-1, k_len, fgas_pair.shape[-1])
    vm_f = np.broadcast_to(valid_mask, n_mergers.shape).reshape(-1, k_len)

    lo_l = np.log10(mu_lo) - 1e-5
    hi_l = np.log10(mu_hi) + (1e-3 if mu_hi >= 1.0 else -1e-5)

    n_tot = nm_f.shape[0]
    has_m = np.zeros(n_tot, dtype=bool)
    t_m = np.full(n_tot, np.nan, dtype=np.float32)
    is_w = np.zeros(n_tot, dtype=bool)

    for i in range(n_tot):
        for k in range(1, k_len):
            if not vm_f[i, k]:
                continue
            cnt = int(nm_f[i, k])
            if cnt <= 0:
                continue
            for m in range(min(cnt, lmu_f.shape[-1])):
                if lo_l <= lmu_f[i, k, m] <= hi_l:
                    has_m[i] = True
                    # Midpoint of bin (t_grid[k-1], t_grid[k]]
                    t_m[i] = 0.5 * (float(t_grid[k - 1]) + float(t_grid[k]))
                    is_w[i] = bool(fg_f[i, k, m] >= WET_THRESH)
                    break
            if has_m[i]:
                break

    return has_m.reshape(lead_shape), t_m.reshape(lead_shape), is_w.reshape(lead_shape)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bins_info = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            p_mean = float(np.mean(y_prob[mask]))
            y_mean = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(p_mean - y_mean)
            bins_info.append(
                {
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "n": cnt,
                    "pred_prob": p_mean,
                    "emp_freq": y_mean,
                }
            )
    return float(ece), bins_info


def evaluate_ext1_multiz(
    meta_eval: pd.DataFrame,
    true_vm: np.ndarray,
    true_mpb: np.ndarray,
    true_nm: np.ndarray,
    true_lmu: np.ndarray,
    true_fgp: np.ndarray,
    t_grid: np.ndarray,
    samples_by_level: dict[str, dict[str, np.ndarray]],
) -> None:
    print("\n=== Ext 1: Multi-Redshift & Unseen-Redshift Calibration ===", flush=True)
    eval_levels = ["L0_Prior", "L1_Basic", "L2_PopStruct", "L3_Env"]
    prior_mpb = samples_by_level["L0_Prior"]["mpb_features"]

    rows = []
    curve_rows = []
    for snap in sorted(meta_eval["snap"].unique(), reverse=True):
        s_mask = (meta_eval["snap"].to_numpy() == snap)
        z_val = float(meta_eval.loc[s_mask, "z_obs"].iloc[0])
        split_type = str(meta_eval.loc[s_mask, "split"].iloc[0])  # 'test' or 'unseen_z'
        n_gal = int(s_mask.sum())
        vm_s = true_vm[s_mask]
        mpb_s = true_mpb[s_mask]
        t50_true = compute_t50(mpb_s[:, :, 0], t_grid, vm_s)

        for lv in eval_levels:
            samp_mpb = samples_by_level[lv]["mpb_features"][s_mask]
            pr_mpb = prior_mpb[s_mask]
            t50_samp = compute_t50(samp_mpb[:, :, :, 0], t_grid, vm_s[:, None, :])
            t50_crps = float(np.mean(crps_ensemble(t50_samp, t50_true)))
            q10, q90 = np.percentile(t50_samp, [10, 90], axis=1)
            t50_cov80 = float(np.mean((t50_true >= q10) & (t50_true <= q90)))

            # Continuous trajectory metrics per valid step
            cov80_by_feat: dict[str, list[float]] = {c: [] for c in MPB_NAMES}
            skill_by_feat: dict[str, list[float]] = {c: [] for c in MPB_NAMES}
            for k in range(1, len(t_grid)):
                v = vm_s[:, k]
                if v.sum() < 20:
                    continue
                for c_i, cname in enumerate(MPB_NAMES):
                    yt = mpb_s[v, k, c_i]
                    slv = samp_mpb[v, :, k, c_i]
                    spr = pr_mpb[v, :, k, c_i]
                    c_lv = crps_ensemble(slv, yt)
                    c_pr = crps_ensemble(spr, yt)
                    skill = float(1.0 - np.mean(c_lv) / max(np.mean(c_pr), 1e-8))
                    qq10, qq90 = np.percentile(slv, [10, 90], axis=1)
                    c80 = float(np.mean((yt >= qq10) & (yt <= qq90)))
                    cov80_by_feat[cname].append(c80)
                    skill_by_feat[cname].append(skill)
                    if cname in ("dlog_mstar", "f_gas"):
                        curve_rows.append(
                            {
                                "snap": int(snap),
                                "z_obs": round(z_val, 3),
                                "split_type": split_type,
                                "level": lv,
                                "feature": cname,
                                "t_lb_gyr": float(t_grid[k]),
                                "n_valid": int(v.sum()),
                                "crps_skill": skill,
                                "cov80": c80,
                            }
                        )

            # Major merger AUROC in 0-1.5 Gyr (valid even at z=3.0!)
            k_end = 3  # 1.5 Gyr
            v_m = vm_s[:, k_end]
            auroc_maj = np.nan
            if v_m.sum() >= 30:
                tf = extract_window_event(true_nm[s_mask][v_m], true_lmu[s_mask][v_m], true_fgp[s_mask][v_m], 1, k_end, 0.25, 1.0).astype(int)
                sf = extract_window_event(
                    samples_by_level[lv]["n_mergers"][s_mask][v_m],
                    samples_by_level[lv]["merger_log_mu"][s_mask][v_m],
                    samples_by_level[lv]["merger_fgas_pair"][s_mask][v_m],
                    1, k_end, 0.25, 1.0,
                )
                if tf.sum() >= 5 and (len(tf) - tf.sum()) >= 5:
                    auroc_maj = float(roc_auc_score(tf, np.mean(sf, axis=1)))

            rows.append(
                {
                    "snap": int(snap),
                    "z_obs": round(z_val, 3),
                    "split_type": split_type,
                    "n_gal": n_gal,
                    "level": lv,
                    "dlog_mstar_cov80": float(np.mean(cov80_by_feat["dlog_mstar"])) if cov80_by_feat["dlog_mstar"] else np.nan,
                    "fgas_cov80": float(np.mean(cov80_by_feat["f_gas"])) if cov80_by_feat["f_gas"] else np.nan,
                    "dlog_mstar_skill_mean": float(np.mean(skill_by_feat["dlog_mstar"])) if skill_by_feat["dlog_mstar"] else np.nan,
                    "dlog_mstar_skill_1gyr": next((r["crps_skill"] for r in curve_rows if r["snap"] == snap and r["level"] == lv and r["feature"] == "dlog_mstar" and r["t_lb_gyr"] == 1.0), np.nan),
                    "t50_crps": t50_crps,
                    "t50_cov80": t50_cov80,
                    "major_auroc_0_1p5gyr": auroc_maj,
                }
            )

    df_cal = pd.DataFrame(rows)
    df_curv = pd.DataFrame(curve_rows)
    df_cal.to_csv(RESULTS_DIR / "ext1_multiz_calibration.csv", index=False)
    df_curv.to_csv(RESULTS_DIR / "ext1_multiz_curves.csv", index=False)
    print(df_cal[df_cal["level"] == "L2_PopStruct"].to_string(index=False))


def evaluate_ext2_wet_dry(
    meta_test: pd.DataFrame,
    true_vm: np.ndarray,
    true_nm: np.ndarray,
    true_lmu: np.ndarray,
    true_fgp: np.ndarray,
    t_grid: np.ndarray,
    samples_by_level: dict[str, dict[str, np.ndarray]],
) -> None:
    print("\n=== Ext 2: Both-Galaxies Wet/Dry Merger Posterior & SFR/Z/Color Constraints ===", flush=True)
    ladder = [
        "L0_Prior",
        "L0_MstarOnly",
        "L1_Basic",
        "L1_plus_Z",
        "L1_plus_Color",
        "L1_plus_Re",
        "L1_plus_Env",
        "L1_plus_fgas",
        "L2_PopStruct",
        "L3_Env",
    ]
    windows = [
        ("0-1Gyr", 1, 2),
        ("1-2Gyr", 3, 4),
        ("2-4Gyr", 5, 8),
        ("4-7Gyr", 9, 14),
        ("0-3Gyr", 1, 6),
        ("0-7Gyr", 1, 14),
    ]

    rows = []
    rel_rows = []
    for w_name, ks, ke in windows:
        v_mask = true_vm[:, ke]
        # True merger with mu >= 0.10 in window
        true_has_m = extract_window_event(true_nm[v_mask], true_lmu[v_mask], true_fgp[v_mask], ks, ke, 0.10, 1.0, "all")
        true_has_wet = extract_window_event(true_nm[v_mask], true_lmu[v_mask], true_fgp[v_mask], ks, ke, 0.10, 1.0, "wet")
        merged_idx = np.where(true_has_m)[0]
        if len(merged_idx) < 30:
            continue
        y_wet = true_has_wet[merged_idx].astype(int)
        if y_wet.sum() < 10 or (len(y_wet) - y_wet.sum()) < 10:
            continue

        # Prior baseline for Brier skill & entropy reduction
        pr_s = samples_by_level["L0_Prior"]
        pr_m = extract_window_event(pr_s["n_mergers"][v_mask][merged_idx], pr_s["merger_log_mu"][v_mask][merged_idx], pr_s["merger_fgas_pair"][v_mask][merged_idx], ks, ke, 0.10, 1.0, "all")
        pr_w = extract_window_event(pr_s["n_mergers"][v_mask][merged_idx], pr_s["merger_log_mu"][v_mask][merged_idx], pr_s["merger_fgas_pair"][v_mask][merged_idx], ks, ke, 0.10, 1.0, "wet")
        p_wet_prior = (pr_w.sum(axis=1) + 0.5) / (pr_m.sum(axis=1) + 1.0)
        brier_prior = float(brier_score_loss(y_wet, p_wet_prior))
        h_prior = float(np.mean(binary_entropy_bits(p_wet_prior)))

        for lv in ladder:
            if lv not in samples_by_level:
                continue
            s = samples_by_level[lv]
            sm = extract_window_event(s["n_mergers"][v_mask][merged_idx], s["merger_log_mu"][v_mask][merged_idx], s["merger_fgas_pair"][v_mask][merged_idx], ks, ke, 0.10, 1.0, "all")
            sw = extract_window_event(s["n_mergers"][v_mask][merged_idx], s["merger_log_mu"][v_mask][merged_idx], s["merger_fgas_pair"][v_mask][merged_idx], ks, ke, 0.10, 1.0, "wet")
            # Conditional posterior P(wet | merger in window, x_obs) with Laplace smoothing
            p_wet = (sw.sum(axis=1) + 0.5 * p_wet_prior) / (sm.sum(axis=1) + 0.5)
            p_wet = np.clip(p_wet, 1e-4, 1.0 - 1e-4)

            auroc = float(roc_auc_score(y_wet, p_wet))
            brier = float(brier_score_loss(y_wet, p_wet))
            brier_skill = 1.0 - brier / max(brier_prior, 1e-8)
            h_post = float(np.mean(binary_entropy_bits(p_wet)))
            delta_h = h_prior - h_post
            ece, bins_info = compute_ece(y_wet, p_wet, n_bins=8)

            rows.append(
                {
                    "window": w_name,
                    "level": lv,
                    "n_merged": int(len(y_wet)),
                    "true_wet_frac": float(np.mean(y_wet)),
                    "pred_wet_mean": float(np.mean(p_wet)),
                    "auroc": auroc,
                    "brier": brier,
                    "brier_skill": brier_skill,
                    "ece": ece,
                    "h_prior_bits": h_prior,
                    "h_post_bits": h_post,
                    "delta_h_bits": delta_h,
                }
            )
            if w_name == "0-3Gyr":
                for bi in bins_info:
                    rel_rows.append({"window": w_name, "level": lv, **bi})

    df_wd = pd.DataFrame(rows)
    df_rel = pd.DataFrame(rel_rows)
    df_wd.to_csv(RESULTS_DIR / "ext2_wet_dry_constraints.csv", index=False)
    df_rel.to_csv(RESULTS_DIR / "ext2_wet_dry_reliability.csv", index=False)
    print(df_wd[df_wd["window"] == "0-3Gyr"][["level", "auroc", "brier_skill", "ece", "delta_h_bits"]].to_string(index=False))


def evaluate_ext3_entropy_map(
    meta_test: pd.DataFrame,
    true_vm: np.ndarray,
    true_nm: np.ndarray,
    true_lmu: np.ndarray,
    true_fgp: np.ndarray,
    t_grid: np.ndarray,
    samples_by_level: dict[str, dict[str, np.ndarray]],
) -> None:
    print("\n=== Ext 3: Information Limit & Single-Observable Entropy Reduction Map ===", flush=True)
    levels = [
        "L0_Prior",
        "L1_Basic",
        "L1_plus_Z",
        "L1_plus_Re",
        "L1_plus_Env",
        "L1_plus_Color",
        "L1_plus_fgas",
        "L2_PopStruct",
        "L3_Env",
    ]
    time_bins = [
        ("0-1Gyr", 1, 2, 0.5),
        ("1-2Gyr", 3, 4, 1.5),
        ("2-3Gyr", 5, 6, 2.5),
        ("3-4Gyr", 7, 8, 3.5),
        ("4-5Gyr", 9, 10, 4.5),
        ("5-6Gyr", 11, 12, 5.5),
        ("6-7Gyr", 13, 14, 6.5),
    ]
    mu_bins = [
        ("Minor_0.05-0.10", 0.05, 0.10),
        ("Interm_0.10-0.25", 0.10, 0.25),
        ("Major_0.25-1.00", 0.25, 1.00),
        ("All_0.05-1.00", 0.05, 1.00),
    ]
    branch_types = ["all", "wet", "dry"]

    prior_s = samples_by_level["L0_Prior"]
    rows = []
    for w_name, ks, ke, t_mid in time_bins:
        v = true_vm[:, ke]
        if v.sum() < 40:
            continue
        for mu_name, mu_lo, mu_hi in mu_bins:
            for btype in branch_types:
                tf = extract_window_event(true_nm[v], true_lmu[v], true_fgp[v], ks, ke, mu_lo, mu_hi, btype).astype(int)
                pr_ev = extract_window_event(prior_s["n_mergers"][v], prior_s["merger_log_mu"][v], prior_s["merger_fgas_pair"][v], ks, ke, mu_lo, mu_hi, btype)
                p_pr = np.clip(np.mean(pr_ev, axis=1), 1e-4, 1.0 - 1e-4)
                h_pr_mean = float(np.mean(binary_entropy_bits(p_pr)))

                for lv in levels:
                    if lv not in samples_by_level:
                        continue
                    s = samples_by_level[lv]
                    ev = extract_window_event(s["n_mergers"][v], s["merger_log_mu"][v], s["merger_fgas_pair"][v], ks, ke, mu_lo, mu_hi, btype)
                    p_post = np.clip(np.mean(ev, axis=1), 1e-4, 1.0 - 1e-4)
                    h_post_mean = float(np.mean(binary_entropy_bits(p_post)))
                    delta_h = h_pr_mean - h_post_mean
                    rel_dh = delta_h / max(h_pr_mean, 1e-6)
                    kl_mean = float(np.mean(bernoulli_kl_bits(p_post, p_pr)))
                    auroc = float(roc_auc_score(tf, p_post)) if tf.sum() >= 8 and (len(tf) - tf.sum()) >= 8 else np.nan
                    rows.append(
                        {
                            "level": lv,
                            "window": w_name,
                            "t_mid_gyr": t_mid,
                            "mu_bin": mu_name,
                            "branch_type": btype,
                            "n_valid": int(v.sum()),
                            "true_rate": float(np.mean(tf)),
                            "h_prior_bits": h_pr_mean,
                            "h_post_bits": h_post_mean,
                            "delta_h_bits": delta_h,
                            "rel_delta_h": rel_dh,
                            "kl_bits": kl_mean,
                            "auroc": auroc,
                        }
                    )

    df_map = pd.DataFrame(rows)
    # Add marginal gain over L1_Basic for each single-observable ablation
    l1_ref = df_map[df_map["level"] == "L1_Basic"][["window", "mu_bin", "branch_type", "delta_h_bits", "auroc"]].rename(
        columns={"delta_h_bits": "l1_delta_h_bits", "auroc": "l1_auroc"}
    )
    df_map = df_map.merge(l1_ref, on=["window", "mu_bin", "branch_type"], how="left")
    df_map["marginal_delta_h_vs_L1"] = df_map["delta_h_bits"] - df_map["l1_delta_h_bits"]
    df_map["marginal_auroc_vs_L1"] = df_map["auroc"] - df_map["l1_auroc"]
    df_map.to_csv(RESULTS_DIR / "ext3_entropy_reduction_map.csv", index=False)

    # Compute Information Horizon t_info(mu, level): last t_mid where rel_delta_h >= 0.05 (5% of prior entropy)
    hor_rows = []
    for lv in ["L1_Basic", "L1_plus_Z", "L1_plus_Re", "L1_plus_Env", "L1_plus_Color", "L2_PopStruct", "L3_Env"]:
        for mu_name, _, _ in mu_bins:
            sub = df_map[(df_map["level"] == lv) & (df_map["mu_bin"] == mu_name) & (df_map["branch_type"] == "all")].sort_values("t_mid_gyr")
            above = sub[sub["rel_delta_h"] >= 0.05]
            t_hor = float(above["t_mid_gyr"].max() + 0.5) if len(above) > 0 else 0.0
            hor_rows.append(
                {
                    "level": lv,
                    "mu_bin": mu_name,
                    "t_info_horizon_gyr": t_hor,
                    "peak_delta_h_bits": float(sub["delta_h_bits"].max()),
                    "peak_rel_delta_h": float(sub["rel_delta_h"].max()),
                    "peak_auroc": float(sub["auroc"].max()),
                }
            )
    df_hor = pd.DataFrame(hor_rows)
    df_hor.to_csv(RESULTS_DIR / "ext3_info_horizon.csv", index=False)
    print(df_hor[df_hor["mu_bin"] == "Major_0.25-1.00"].to_string(index=False))


def evaluate_ext4_cross_sim(
    tng_test_meta: pd.DataFrame,
    tng_test_trees: dict[str, np.ndarray],
    device: torch.device,
    only_sim: str | None = None,
) -> None:
    print("\n=== Ext 4: Zero-Shot Cross-Simulation Validation (EAGLE, SIMBA, Astrid, Illustris-1, TNG300-1) ===", flush=True)
    datasets: list[tuple[str, pd.DataFrame, dict[str, np.ndarray], list[str]]] = []
    if only_sim is None or only_sim == "TNG100-1 (In-Domain)":
        datasets.append(("TNG100-1 (In-Domain)", tng_test_meta, tng_test_trees, ["L1_Basic", "L2_Phys", "L2_PopStruct"]))

    for sim_label, meta_p, tree_p, levels in [
        ("EAGLE", DERIVED_DIR / "cross_eagle_metadata.parquet", DERIVED_DIR / "cross_eagle_trees.npz", ["L1_Basic", "L2_Phys", "L3_PhysEnv"]),
        ("CAMELS-SIMBA", DERIVED_DIR / "cross_simba_metadata.parquet", DERIVED_DIR / "cross_simba_trees.npz", ["L1_Basic", "L2_Phys", "L3_PhysEnv"]),
        ("CAMELS-Astrid", DERIVED_DIR / "cross_astrid_metadata.parquet", DERIVED_DIR / "cross_astrid_trees.npz", ["L1_Basic", "L2_Phys", "L3_PhysEnv"]),
        ("Illustris-1", DERIVED_DIR / "cross_illustris1_metadata.parquet", DERIVED_DIR / "cross_illustris1_trees.npz", ["L1_Basic", "L2_Phys", "L2_PopStruct"]),
        ("TNG300-1", DERIVED_DIR / "tng300_metadata.parquet", DERIVED_DIR / "tng300_pruned_trees.npz", ["L1_Basic", "L2_Phys", "L2_PopStruct"]),
    ]:
        if only_sim is not None and sim_label != only_sim:
            continue
        if not meta_p.exists() or not tree_p.exists():
            print(f"  [skip] {sim_label} not found.")
            continue
        m_df = pd.read_parquet(meta_p)
        npz = np.load(tree_p)
        t_dict = {k: npz[k] for k in npz.files}
        if "age_obs_gyr" not in m_df.columns:
            snaps_df = pd.read_csv(DERIVED_DIR / "snapshots.csv")
            age_map = dict(zip(snaps_df["snap"].astype(int), snaps_df["age_gyr"].astype(float)))
            m_df["age_obs_gyr"] = m_df["snap"].map(age_map).fillna(13.8).astype(np.float32)
        if "merger_fgas_pair" not in t_dict:
            # Algebraic reconstruction for TNG300-1 v1 npz
            sys.path.insert(0, str(ROOT / "scripts"))
            from importlib import import_module
            mod22 = import_module("22_fetch_multiz_tng100")
            pri_fg = np.broadcast_to(t_dict["mpb_features"][:, :, 1:2], t_dict["merger_fgas"].shape)
            fgp = mod22.compute_pair_fgas_from_components(pri_fg, t_dict["merger_fgas"], t_dict["merger_log_mu"])
            slot_idx = np.arange(t_dict["merger_fgas"].shape[-1])
            pres = t_dict["n_mergers"][:, :, None] > slot_idx
            t_dict["merger_fgas_pair"] = np.where(pres, fgp, 0.0).astype(np.float32)
        # Subsample very large SIMBA/Astrid sets to max 1,200 galaxies stratified by snap for fast S=64 sampling
        if len(m_df) > 1200:
            rng = np.random.default_rng(77)
            keep_idx = []
            for sn, grp in m_df.groupby("snap"):
                take = min(len(grp), 240)
                keep_idx.extend(rng.choice(grp.index.to_numpy(), size=take, replace=False).tolist())
            keep_idx = np.sort(np.array(keep_idx))
            m_df = m_df.iloc[keep_idx].reset_index(drop=True)
            t_dict = {k: (v[keep_idx] if k != "t_grid" else v) for k, v in t_dict.items()}
        datasets.append((sim_label, m_df, t_dict, levels))

    mu_bins = [
        ("All_mu>=0.05", 0.05, 1.00),
        ("Minor_0.05-0.25", 0.05, 0.25),
        ("Major_mu>=0.25", 0.25, 1.00),
    ]
    z_bins = [
        ("All_z", -0.1, 4.0),
        ("Low_z (z<0.75)", -0.1, 0.75),
        ("Mid_z (0.75<=z<1.5)", 0.75, 1.50),
        ("High_z (z>=1.5)", 1.50, 4.0),
    ]

    mtime_rows = []
    wd_rows = []
    rel_rows = []

    for sim_label, m_df, t_dict, levels in datasets:
        t_grid = t_dict["t_grid"]
        vm = t_dict["valid_mask"]
        true_nm = t_dict["n_mergers"]
        true_lmu = t_dict["merger_log_mu"]
        true_fgp = t_dict["merger_fgas_pair"]
        true_mpb = t_dict["mpb_features"]
        z_arr = m_df["z_obs"].to_numpy()
        print(f"  Evaluating {sim_label} (N={len(m_df)})...", flush=True)

        for lv in levels:
            samp = sample_level_v2(lv, m_df, t_grid, device, n_samples=N_POSTERIOR_SAMPLES, seed=2026)

            # 1. Merger-time CI coverage & bias by z_bin and mu_bin
            for mu_name, mu_lo, mu_hi in mu_bins:
                t_has, t_tm, t_wet = most_recent_merger_time_and_wet(
                    true_nm, true_lmu, true_fgp, vm, t_grid, mu_lo, mu_hi
                )
                s_has, s_tm, s_wet = most_recent_merger_time_and_wet(
                    samp["n_mergers"], samp["merger_log_mu"], samp["merger_fgas_pair"], vm[:, None, :], t_grid, mu_lo, mu_hi
                )
                for z_name, z_lo, z_hi in z_bins:
                    sel = t_has & (z_arr >= z_lo) & (z_arr < z_hi)
                    idxs = np.where(sel)[0]
                    if len(idxs) < 15:
                        continue
                    cov80_list, bias_list, mae_list = [], [], []
                    for i in idxs:
                        valid_s = s_has[i]
                        if valid_s.sum() < 5:
                            continue
                        t_samps = s_tm[i, valid_s]
                        q10, q50, q90 = np.percentile(t_samps, [10, 50, 90])
                        yt = float(t_tm[i])
                        # Add +/-0.25 Gyr bin half-width tolerance for discrete 0.5 Gyr grid
                        cov80_list.append(float((yt >= q10 - 0.25) and (yt <= q90 + 0.25)))
                        bias_list.append(float(q50 - yt))
                        mae_list.append(float(abs(q50 - yt)))
                    if len(cov80_list) >= 10:
                        mtime_rows.append(
                            {
                                "sim": sim_label,
                                "level": lv,
                                "z_bin": z_name,
                                "mu_bin": mu_name,
                                "n_merged": len(cov80_list),
                                "t_merge_cov80": float(np.mean(cov80_list)),
                                "t_merge_bias_gyr": float(np.mean(bias_list)),
                                "t_merge_mae_gyr": float(np.mean(mae_list)),
                            }
                        )

            # 2. Wet/Dry predicted probability vs empirical frequency (for mergers mu >= 0.10)
            t_has10, _, t_wet10 = most_recent_merger_time_and_wet(true_nm, true_lmu, true_fgp, vm, t_grid, 0.10, 1.00)
            s_has10, _, s_wet10 = most_recent_merger_time_and_wet(
                samp["n_mergers"], samp["merger_log_mu"], samp["merger_fgas_pair"], vm[:, None, :], t_grid, 0.10, 1.00
            )
            for z_name, z_lo, z_hi in z_bins:
                sel = t_has10 & (z_arr >= z_lo) & (z_arr < z_hi)
                idxs = np.where(sel)[0]
                if len(idxs) < 20:
                    continue
                y_w = t_wet10[idxs].astype(int)
                p_w = (s_wet10[idxs].sum(axis=1) + 0.5) / (s_has10[idxs].sum(axis=1) + 1.0)
                ece, bins_info = compute_ece(y_w, p_w, n_bins=7)
                auroc = float(roc_auc_score(y_w, p_w)) if y_w.sum() >= 5 and (len(y_w) - y_w.sum()) >= 5 else np.nan
                brier = float(brier_score_loss(y_w, p_w))
                wd_rows.append(
                    {
                        "sim": sim_label,
                        "level": lv,
                        "z_bin": z_name,
                        "n_merged": int(len(y_w)),
                        "emp_wet_frac": float(np.mean(y_w)),
                        "pred_wet_mean": float(np.mean(p_w)),
                        "wet_prob_bias": float(np.mean(p_w) - np.mean(y_w)),
                        "ece": ece,
                        "brier": brier,
                        "auroc": auroc,
                    }
                )
                if z_name == "All_z" and lv == "L2_Phys":
                    for bi in bins_info:
                        rel_rows.append({"sim": sim_label, "level": lv, **bi})

    df_mt = pd.DataFrame(mtime_rows)
    df_wd = pd.DataFrame(wd_rows)
    df_rel = pd.DataFrame(rel_rows)
    if only_sim is not None:
        for df_new, fname in [
            (df_mt, "ext4_cross_sim_merger_time.csv"),
            (df_wd, "ext4_cross_sim_wet_dry.csv"),
            (df_rel, "ext4_cross_sim_wet_dry_reliability.csv"),
        ]:
            p = RESULTS_DIR / fname
            if p.exists():
                df_old = pd.read_csv(p)
                df_old = df_old[df_old["sim"] != only_sim]
                df_merged = pd.concat([df_old, df_new], ignore_index=True)
            else:
                df_merged = df_new
            df_merged.to_csv(p, index=False)
        df_mt = pd.read_csv(RESULTS_DIR / "ext4_cross_sim_merger_time.csv")
        df_wd = pd.read_csv(RESULTS_DIR / "ext4_cross_sim_wet_dry.csv")
    else:
        df_mt.to_csv(RESULTS_DIR / "ext4_cross_sim_merger_time.csv", index=False)
        df_wd.to_csv(RESULTS_DIR / "ext4_cross_sim_wet_dry.csv", index=False)
        df_rel.to_csv(RESULTS_DIR / "ext4_cross_sim_wet_dry_reliability.csv", index=False)
    print("\n--- Cross-Sim Merger-Time Calibration (L2_Phys, All_z) ---")
    print(df_mt[(df_mt["level"] == "L2_Phys") & (df_mt["z_bin"] == "All_z")].to_string(index=False))
    print("\n--- Cross-Sim Wet/Dry Reliability (L2_Phys, All_z) ---")
    print(df_wd[(df_wd["level"] == "L2_Phys") & (df_wd["z_bin"] == "All_z")].to_string(index=False))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-sim", type=str, default=None, help="Evaluate only one cross-sim dataset and merge into ext4 CSVs")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if args.only_sim is not None:
        evaluate_ext4_cross_sim(pd.DataFrame(), {}, device, only_sim=args.only_sim)
        print(f"\nIncremental cross-sim evaluation for {args.only_sim} completed!", flush=True)
        return

    meta = pd.read_parquet(DERIVED_DIR / "v2_multiz_metadata.parquet")
    npz = np.load(DERIVED_DIR / "v2_multiz_trees.npz")
    t_grid = npz["t_grid"]

    # Eval set for Ext 1: both held-out 'test' (z=0,0.5,1,2,3) and 'unseen_z' (z=0.2,1.5,2.44)
    eval_mask = meta["split"].isin(["test", "unseen_z"]).to_numpy()
    eval_idx = np.where(eval_mask)[0]
    meta_eval = meta.iloc[eval_idx].reset_index(drop=True)
    eval_vm = npz["valid_mask"][eval_idx]
    eval_mpb = npz["mpb_features"][eval_idx]
    eval_nm = npz["n_mergers"][eval_idx]
    eval_lmu = npz["merger_log_mu"][eval_idx]
    eval_fgp = npz["merger_fgas_pair"][eval_idx]

    # Sample all trained levels on meta_eval (with disk cache for fast re-runs)
    cache_dir = RESULTS_DIR / "samples_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    samples_eval: dict[str, dict[str, np.ndarray]] = {}
    for lv in OBS_LEVELS_V2:
        if not (MODELS_DIR / f"{lv}.pt").exists():
            print(f"  [skip] {lv} checkpoint missing")
            continue
        cp = cache_dir / f"{lv}.npz"
        if cp.exists():
            z = np.load(cp)
            samples_eval[lv] = {k: z[k] for k in z.files}
            print(f"Loaded cached samples for {lv} ({len(meta_eval)} gal)", flush=True)
        else:
            print(f"Sampling {lv} on {len(meta_eval)} eval galaxies (test + unseen_z)...", flush=True)
            samples_eval[lv] = sample_level_v2(lv, meta_eval, t_grid, device, n_samples=N_POSTERIOR_SAMPLES, seed=2026)
            np.savez_compressed(cp, **samples_eval[lv])

    # 1. Ext 1: Multi-z & Unseen-z Calibration
    evaluate_ext1_multiz(meta_eval, eval_vm, eval_mpb, eval_nm, eval_lmu, eval_fgp, t_grid, samples_eval)

    # Restrict to in-domain test split for Ext 2 & Ext 3
    test_sub = (meta_eval["split"].to_numpy() == "test")
    meta_test = meta_eval.loc[test_sub].reset_index(drop=True)
    samples_test = {lv: {k: v[test_sub] for k, v in d.items()} for lv, d in samples_eval.items()}

    # 2. Ext 2: Wet/Dry Constraints
    evaluate_ext2_wet_dry(
        meta_test, eval_vm[test_sub], eval_nm[test_sub], eval_lmu[test_sub], eval_fgp[test_sub], t_grid, samples_test
    )

    # 3. Ext 3: Information Limit & Single-Observable Entropy Reduction Map
    evaluate_ext3_entropy_map(
        meta_test, eval_vm[test_sub], eval_nm[test_sub], eval_lmu[test_sub], eval_fgp[test_sub], t_grid, samples_test
    )

    # 4. Ext 4: Zero-Shot Cross-Simulation Validation
    tng_test_trees = {
        "t_grid": t_grid,
        "valid_mask": eval_vm[test_sub],
        "mpb_features": eval_mpb[test_sub],
        "n_mergers": eval_nm[test_sub],
        "merger_log_mu": eval_lmu[test_sub],
        "merger_fgas_pair": eval_fgp[test_sub],
    }
    evaluate_ext4_cross_sim(meta_test, tng_test_trees, device)
    print("\nAll 4 extension evaluations completed successfully!", flush=True)


if __name__ == "__main__":
    main()
