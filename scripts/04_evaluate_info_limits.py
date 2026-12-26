#!/usr/bin/env python3
"""Evaluate Conditional Tree-GNN posteriors, calibration, and observable information limits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tree_gnn import ConditionalTreeGNN, OBS_LEVELS

DERIVED_DIR = ROOT / "data" / "derived"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

N_POSTERIOR_SAMPLES = 64
MPB_NAMES = ["dlog_mstar", "f_gas", "log_ssfr", "log_zstar"]


def crps_ensemble(samples: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Empirical CRPS for ensemble samples shape (N, S) and y_true shape (N,)."""
    # CRPS = E|X - y| - 0.5 * E|X - X'|
    term1 = np.mean(np.abs(samples - y_true[:, None]), axis=1)
    # Sort samples along S to compute E|X - X'| in O(S log S)
    s_sorted = np.sort(samples, axis=1)
    s_len = samples.shape[1]
    weights = 2 * np.arange(s_len) - s_len + 1
    term2 = np.sum(s_sorted * weights[None, :], axis=1) / (s_len * s_len)
    return term1 - term2


def compute_t50_from_mpb(dlog_mstar: np.ndarray, t_grid: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute formation lookback time t50 (when dlog_mstar drops to log10(0.5)) for array (..., K)."""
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


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def bootstrap_ci(values: np.ndarray, fn, n_boot: int = 300, seed: int = 123) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats.append(fn(values[idx]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def sample_level(
    level_name: str,
    meta_test: pd.DataFrame,
    t_grid: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    ckpt = torch.load(MODELS_DIR / f"{level_name}.pt", map_location=device, weights_only=False)
    obs_cols = ckpt["obs_cols"]
    model = ConditionalTreeGNN(
        obs_dim=len(obs_cols),
        hidden_dim=ckpt["hidden_dim"],
        n_gnn_layers=ckpt["n_gnn_layers"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    obs_raw = meta_test[obs_cols].to_numpy(dtype=np.float32)
    obs_norm = (obs_raw - ckpt["obs_mean"]) / ckpt["obs_std"]

    mpb_mean = torch.tensor(ckpt["mpb_mean"], dtype=torch.float32, device=device)
    mpb_std = torch.tensor(ckpt["mpb_std"], dtype=torch.float32, device=device)
    t_grid_t = torch.tensor(t_grid, dtype=torch.float32, device=device)

    torch.manual_seed(2026)
    out_mpb, out_nm, out_lmu, out_fg = [], [], [], []
    bsz = 64
    for start in range(0, len(meta_test), bsz):
        ox = torch.tensor(obs_norm[start : start + bsz], dtype=torch.float32, device=device)
        res = model.sample_trees(ox, t_grid_t, mpb_mean, mpb_std, n_samples=N_POSTERIOR_SAMPLES)
        out_mpb.append(res["mpb_features"].cpu().numpy())
        out_nm.append(res["n_mergers"].cpu().numpy())
        out_lmu.append(res["merger_log_mu"].cpu().numpy())
        out_fg.append(res["merger_fgas"].cpu().numpy())

    return {
        "mpb_features": np.concatenate(out_mpb, axis=0),  # (N, S, K, 4)
        "n_mergers": np.concatenate(out_nm, axis=0),      # (N, S, K)
        "merger_log_mu": np.concatenate(out_lmu, axis=0), # (N, S, K, 2)
        "merger_fgas": np.concatenate(out_fg, axis=0),    # (N, S, K, 2)
    }


def extract_merger_flags(
    n_mergers: np.ndarray,
    log_mu: np.ndarray,
    fgas: np.ndarray,
    k_start: int,
    k_end: int,
) -> dict[str, np.ndarray]:
    """Compute boolean event flags in step slice [k_start, k_end] (inclusive).
    Works for both true arrays (N, K, ...) and sampled arrays (N, S, K, ...).
    """
    sl_nm = n_mergers[..., k_start : k_end + 1]
    sl_lmu = log_mu[..., k_start : k_end + 1, :]
    sl_fg = fgas[..., k_start : k_end + 1, :]

    # Slot presence mask: shape (..., W, 2)
    slot_idx = np.arange(sl_lmu.shape[-1])
    present = sl_nm[..., None] > slot_idx

    any_m = np.any(present, axis=(-2, -1))
    major = np.any(present & (sl_lmu >= np.log10(0.25)), axis=(-2, -1))
    minor = np.any(present & (sl_lmu < np.log10(0.25)) & (sl_lmu >= np.log10(0.05)), axis=(-2, -1))
    wet = np.any(present & (sl_lmu >= np.log10(0.10)) & (sl_fg >= 0.20), axis=(-2, -1))
    dry = np.any(present & (sl_lmu >= np.log10(0.10)) & (sl_fg < 0.20), axis=(-2, -1))
    return {"any": any_m, "major": major, "minor": minor, "wet": wet, "dry": dry}


def main() -> None:
    meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    npz = np.load(DERIVED_DIR / "pruned_trees.npz")
    t_grid = npz["t_grid"]

    test_idx = np.where(meta["split"].to_numpy() == "test")[0]
    meta_test = meta.iloc[test_idx].reset_index(drop=True)
    true_vm = npz["valid_mask"][test_idx]
    true_mpb = npz["mpb_features"][test_idx]
    true_nm = npz["n_mergers"][test_idx]
    true_lmu = npz["merger_log_mu"][test_idx]
    true_fg = npz["merger_fgas"][test_idx]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Evaluating on {len(meta_test)} FoF/spatially-independent test galaxies (S={N_POSTERIOR_SAMPLES})...")

    samples_by_level: dict[str, dict[str, np.ndarray]] = {}
    for level_name in OBS_LEVELS:
        print(f"  Sampling posterior trees for {level_name}...")
        samples_by_level[level_name] = sample_level(level_name, meta_test, t_grid, device)

    # ------------------------------------------------------------------
    # 1. Continuous trajectory info gain & calibration vs lookback time
    # ------------------------------------------------------------------
    cont_rows = []
    cal_rows = []
    pit_store = {}

    prior_samples = samples_by_level["L0_Prior"]["mpb_features"]

    for level_name in OBS_LEVELS:
        samp = samples_by_level[level_name]["mpb_features"]  # (N, S, K, 4)
        for c_i, cname in enumerate(MPB_NAMES):
            # Aggregate calibration over all valid steps k>=1
            cov50_all, cov80_all, cov90_all, pit_all = [], [], [], []
            for k in range(1, len(t_grid)):
                v = true_vm[:, k]
                if v.sum() < 20:
                    continue
                y_t = true_mpb[v, k, c_i]
                s_lv = samp[v, :, k, c_i]
                s_pr = prior_samples[v, :, k, c_i]

                var_lv = np.var(s_lv, axis=1)
                var_pr = np.var(s_pr, axis=1)
                crps_lv = crps_ensemble(s_lv, y_t)
                crps_pr = crps_ensemble(s_pr, y_t)

                # Variance reduction & CRPS skill score vs L0_Prior
                vr_mean = float(1.0 - np.mean(var_lv) / max(np.mean(var_pr), 1e-8))
                crps_skill = float(1.0 - np.mean(crps_lv) / max(np.mean(crps_pr), 1e-8))

                # Bootstrap 95% CI on CRPS skill & variance reduction
                pair_vr = np.stack([var_lv, var_pr], axis=1)
                vr_lo, vr_hi = bootstrap_ci(
                    pair_vr, lambda a: 1.0 - np.mean(a[:, 0]) / max(np.mean(a[:, 1]), 1e-8)
                )
                pair_crps = np.stack([crps_lv, crps_pr], axis=1)
                cs_lo, cs_hi = bootstrap_ci(
                    pair_crps, lambda a: 1.0 - np.mean(a[:, 0]) / max(np.mean(a[:, 1]), 1e-8)
                )

                # Coverage & PIT
                q05, q10, q25, q75, q90, q95 = np.percentile(s_lv, [5, 10, 25, 75, 90, 95], axis=1)
                cov50 = float(np.mean((y_t >= q25) & (y_t <= q75)))
                cov80 = float(np.mean((y_t >= q10) & (y_t <= q90)))
                cov90 = float(np.mean((y_t >= q05) & (y_t <= q95)))
                pit = np.mean(s_lv <= y_t[:, None], axis=1)

                cov50_all.append(cov50)
                cov80_all.append(cov80)
                cov90_all.append(cov90)
                pit_all.append(pit)

                cont_rows.append(
                    {
                        "level": level_name,
                        "feature": cname,
                        "step": k,
                        "t_lb_gyr": float(t_grid[k]),
                        "n_valid": int(v.sum()),
                        "post_std_mean": float(np.mean(np.sqrt(var_lv))),
                        "prior_std_mean": float(np.mean(np.sqrt(var_pr))),
                        "var_reduction": vr_mean,
                        "var_reduction_lo": vr_lo,
                        "var_reduction_hi": vr_hi,
                        "crps": float(np.mean(crps_lv)),
                        "crps_skill": crps_skill,
                        "crps_skill_lo": cs_lo,
                        "crps_skill_hi": cs_hi,
                        "cov50": cov50,
                        "cov80": cov80,
                        "cov90": cov90,
                    }
                )

            pit_concat = np.concatenate(pit_all)
            pit_store[f"{level_name}_{cname}"] = pit_concat
            cal_rows.append(
                {
                    "level": level_name,
                    "feature": cname,
                    "cov50_mean": float(np.mean(cov50_all)),
                    "cov80_mean": float(np.mean(cov80_all)),
                    "cov90_mean": float(np.mean(cov90_all)),
                    "pit_mean": float(np.mean(pit_concat)),
                    "pit_std": float(np.std(pit_concat)),
                }
            )

    # Also compute per-redshift CRPS skill for dlog_mstar (multi-redshift horizon comparison)
    z_rows = []
    for snap_val in sorted(meta_test["snap"].unique()):
        z_mask = (meta_test["snap"].to_numpy() == snap_val)
        z_val = float(meta_test.loc[z_mask, "z_obs"].iloc[0])
        for level_name in OBS_LEVELS:
            samp = samples_by_level[level_name]["mpb_features"]
            for k in range(1, len(t_grid)):
                v = z_mask & true_vm[:, k]
                if v.sum() < 15:
                    continue
                y_t = true_mpb[v, k, 0]  # dlog_mstar
                crps_lv = crps_ensemble(samp[v, :, k, 0], y_t)
                crps_pr = crps_ensemble(prior_samples[v, :, k, 0], y_t)
                skill = float(1.0 - np.mean(crps_lv) / max(np.mean(crps_pr), 1e-8))
                z_rows.append(
                    {
                        "snap": int(snap_val),
                        "z_obs": round(z_val, 3),
                        "level": level_name,
                        "t_lb_gyr": float(t_grid[k]),
                        "n_valid": int(v.sum()),
                        "crps_skill_mstar": skill,
                    }
                )

    pd.DataFrame(cont_rows).to_csv(RESULTS_DIR / "info_gain_continuous.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(RESULTS_DIR / "calibration_summary.csv", index=False)
    pd.DataFrame(z_rows).to_csv(RESULTS_DIR / "info_gain_by_redshift.csv", index=False)
    np.savez_compressed(RESULTS_DIR / "pit_values.npz", **pit_store)

    # ------------------------------------------------------------------
    # 2. Merger event information limits vs lookback window & merger type
    # ------------------------------------------------------------------
    merger_rows = []
    # Sliding 1.0 Gyr windows (2 steps each) AND cumulative [0, T] windows
    windows = [
        ("sliding", 1, 2, "0-1 Gyr", 0.5),
        ("sliding", 3, 4, "1-2 Gyr", 1.5),
        ("sliding", 5, 6, "2-3 Gyr", 2.5),
        ("sliding", 7, 8, "3-4 Gyr", 3.5),
        ("sliding", 9, 10, "4-5 Gyr", 4.5),
        ("sliding", 11, 12, "5-6 Gyr", 5.5),
        ("sliding", 13, 14, "6-7 Gyr", 6.5),
        ("cumulative", 1, 2, "0-1 Gyr", 1.0),
        ("cumulative", 1, 4, "0-2 Gyr", 2.0),
        ("cumulative", 1, 6, "0-3 Gyr", 3.0),
        ("cumulative", 1, 8, "0-4 Gyr", 4.0),
        ("cumulative", 1, 10, "0-5 Gyr", 5.0),
        ("cumulative", 1, 12, "0-6 Gyr", 6.0),
        ("cumulative", 1, 14, "0-7 Gyr", 7.0),
    ]

    for wtype, ks, ke, wlabel, t_mid in windows:
        v = true_vm[:, ke]
        if v.sum() < 25:
            continue
        true_flags = extract_merger_flags(true_nm[v], true_lmu[v], true_fg[v], ks, ke)
        pr_flags = extract_merger_flags(
            samples_by_level["L0_Prior"]["n_mergers"][v],
            samples_by_level["L0_Prior"]["merger_log_mu"][v],
            samples_by_level["L0_Prior"]["merger_fgas"][v],
            ks,
            ke,
        )

        for mtype in ["any", "major", "minor", "wet", "dry"]:
            y_bin = true_flags[mtype].astype(np.int32)
            base_rate = float(np.mean(y_bin))
            if y_bin.sum() < 5 or (len(y_bin) - y_bin.sum()) < 5:
                continue
            p_pr = np.mean(pr_flags[mtype], axis=1)
            brier_pr = float(np.mean((p_pr - y_bin) ** 2))
            h_pr = float(np.mean(binary_entropy(p_pr)))

            for level_name in OBS_LEVELS:
                lv_flags = extract_merger_flags(
                    samples_by_level[level_name]["n_mergers"][v],
                    samples_by_level[level_name]["merger_log_mu"][v],
                    samples_by_level[level_name]["merger_fgas"][v],
                    ks,
                    ke,
                )
                p_lv = np.mean(lv_flags[mtype], axis=1)
                auroc = float(roc_auc_score(y_bin, p_lv))
                brier_lv = float(np.mean((p_lv - y_bin) ** 2))
                bss = float(1.0 - brier_lv / max(brier_pr, 1e-8))
                h_lv = float(np.mean(binary_entropy(p_lv)))
                ig_norm = float((h_pr - h_lv) / max(h_pr, 1e-8))

                merger_rows.append(
                    {
                        "window_type": wtype,
                        "window_label": wlabel,
                        "t_mid_gyr": t_mid,
                        "merger_type": mtype,
                        "level": level_name,
                        "n_valid": int(v.sum()),
                        "n_pos": int(y_bin.sum()),
                        "true_rate": base_rate,
                        "pred_rate": float(np.mean(p_lv)),
                        "auroc": auroc,
                        "brier": brier_lv,
                        "brier_skill": bss,
                        "entropy_reduction": ig_norm,
                    }
                )

    pd.DataFrame(merger_rows).to_csv(RESULTS_DIR / "info_gain_mergers.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Tree-level fidelity (t50, merger rate, progenitor mu, wet fraction)
    # ------------------------------------------------------------------
    true_t50 = compute_t50_from_mpb(true_mpb[:, :, 0], t_grid, true_vm)
    fidelity_rows = []
    # True reference row
    valid_steps = true_vm[:, 1:]
    true_mergers_per_gyr = float(true_nm[:, 1:][valid_steps].sum() / (valid_steps.sum() * 0.5))
    slot_idx = np.arange(true_lmu.shape[-1])
    true_present = (true_nm[:, 1:, None] > slot_idx) & valid_steps[:, :, None]
    true_wet_frac = float(np.mean(true_fg[:, 1:, :][true_present] >= 0.2)) if true_present.any() else np.nan
    true_major_frac = float(np.mean(true_lmu[:, 1:, :][true_present] >= np.log10(0.25))) if true_present.any() else np.nan

    fidelity_rows.append(
        {
            "level": "True_TNG100",
            "t50_median_gyr": float(np.median(true_t50)),
            "t50_iqr_gyr": float(np.percentile(true_t50, 75) - np.percentile(true_t50, 25)),
            "t50_crps": 0.0,
            "t50_cov80": 0.80,
            "mergers_per_gyr": true_mergers_per_gyr,
            "major_frac": true_major_frac,
            "wet_frac": true_wet_frac,
        }
    )

    for level_name in OBS_LEVELS:
        s_mpb = samples_by_level[level_name]["mpb_features"]
        s_nm = samples_by_level[level_name]["n_mergers"]
        s_lmu = samples_by_level[level_name]["merger_log_mu"]
        s_fg = samples_by_level[level_name]["merger_fgas"]

        s_t50 = compute_t50_from_mpb(s_mpb[:, :, :, 0], t_grid, true_vm[:, None, :])  # (N, S)
        t50_crps = float(np.mean(crps_ensemble(s_t50, true_t50)))
        q10, q90 = np.percentile(s_t50, [10, 90], axis=1)
        t50_cov80 = float(np.mean((true_t50 >= q10) & (true_t50 <= q90)))

        vs_rep = np.broadcast_to(valid_steps[:, None, :], s_nm[:, :, 1:].shape)
        gen_rate = float(s_nm[:, :, 1:][vs_rep].sum() / (vs_rep.sum() * 0.5))
        gen_present = (s_nm[:, :, 1:, None] > slot_idx) & vs_rep[:, :, :, None]
        gen_wet = float(np.mean(s_fg[:, :, 1:, :][gen_present] >= 0.2)) if gen_present.any() else np.nan
        gen_major = float(np.mean(s_lmu[:, :, 1:, :][gen_present] >= np.log10(0.25))) if gen_present.any() else np.nan

        fidelity_rows.append(
            {
                "level": level_name,
                "t50_median_gyr": float(np.median(s_t50)),
                "t50_iqr_gyr": float(np.percentile(s_t50, 75) - np.percentile(s_t50, 25)),
                "t50_crps": t50_crps,
                "t50_cov80": t50_cov80,
                "mergers_per_gyr": gen_rate,
                "major_frac": gen_major,
                "wet_frac": gen_wet,
            }
        )

    fid_df = pd.DataFrame(fidelity_rows)
    fid_df.to_csv(RESULTS_DIR / "tree_fidelity.csv", index=False)

    # Save 6 representative z=0 test galaxies for case-study visualization
    z0_indices = np.where((meta_test["snap"].to_numpy() == 99) & true_vm[:, -1])[0]
    # Pick 3 with recent/major mergers and 3 quiet galaxies across mass range
    has_recent_major = np.any(
        (true_nm[z0_indices, 1:7, None] > slot_idx) & (true_lmu[z0_indices, 1:7, :] >= np.log10(0.25)),
        axis=(-2, -1),
    )
    ex_merger = z0_indices[has_recent_major][:3]
    ex_quiet = z0_indices[~has_recent_major][:3]
    ex_ids = np.concatenate([ex_merger, ex_quiet])

    ex_payload = {
        "example_indices": ex_ids,
        "t_grid": t_grid,
        "true_mpb": true_mpb[ex_ids],
        "true_nm": true_nm[ex_ids],
        "true_lmu": true_lmu[ex_ids],
        "true_fg": true_fg[ex_ids],
    }
    for level_name in OBS_LEVELS:
        ex_payload[f"{level_name}_mpb"] = samples_by_level[level_name]["mpb_features"][ex_ids]
        ex_payload[f"{level_name}_nm"] = samples_by_level[level_name]["n_mergers"][ex_ids]
        ex_payload[f"{level_name}_lmu"] = samples_by_level[level_name]["merger_log_mu"][ex_ids]
    np.savez_compressed(RESULTS_DIR / "example_posteriors.npz", **ex_payload)
    meta_test.iloc[ex_ids].to_csv(RESULTS_DIR / "example_galaxies.csv", index=False)

    print("\n--- Calibration Summary ---")
    print(pd.DataFrame(cal_rows).to_string(index=False))
    print("\n--- Tree Fidelity Summary ---")
    print(fid_df.to_string(index=False))


if __name__ == "__main__":
    main()
