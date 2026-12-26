#!/usr/bin/env python3
"""Zero-shot Cross-Simulation Validation: TNG100-1 trained Tree-GNN evaluated on TNG300-1."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from importlib import import_module

mod04 = import_module("04_evaluate_info_limits")
sample_level = mod04.sample_level
crps_ensemble = mod04.crps_ensemble
compute_t50_from_mpb = mod04.compute_t50_from_mpb
extract_merger_flags = mod04.extract_merger_flags
MPB_NAMES = mod04.MPB_NAMES

DERIVED_DIR = ROOT / "data" / "derived"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

CROSS_LEVELS = ["L0_Prior", "L1_Basic", "L2_PopStruct"]

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def main() -> None:
    meta300 = pd.read_parquet(DERIVED_DIR / "tng300_metadata.parquet")
    npz300 = np.load(DERIVED_DIR / "tng300_pruned_trees.npz")
    t_grid = npz300["t_grid"]
    vm = npz300["valid_mask"]
    true_mpb = npz300["mpb_features"]
    true_nm = npz300["n_mergers"]
    true_lmu = npz300["merger_log_mu"]
    true_fg = npz300["merger_fgas"]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Zero-shot evaluating TNG100-1 models on {len(meta300)} TNG300-1 galaxies...")

    samples = {}
    for lv in CROSS_LEVELS:
        print(f"  Sampling {lv} on TNG300-1...")
        samples[lv] = sample_level(lv, meta300, t_grid, device)

    prior_mpb = samples["L0_Prior"]["mpb_features"]
    cont_rows = []
    cal_rows = []

    for lv in CROSS_LEVELS:
        samp = samples[lv]["mpb_features"]
        for c_i, cname in enumerate(MPB_NAMES):
            cov80s, cov90s = [], []
            for k in range(1, len(t_grid)):
                v = vm[:, k]
                if v.sum() < 20:
                    continue
                y_t = true_mpb[v, k, c_i]
                s_lv = samp[v, :, k, c_i]
                s_pr = prior_mpb[v, :, k, c_i]
                crps_lv = crps_ensemble(s_lv, y_t)
                crps_pr = crps_ensemble(s_pr, y_t)
                skill = float(1.0 - np.mean(crps_lv) / max(np.mean(crps_pr), 1e-8))
                q05, q10, q90, q95 = np.percentile(s_lv, [5, 10, 90, 95], axis=1)
                c80 = float(np.mean((y_t >= q10) & (y_t <= q90)))
                c90 = float(np.mean((y_t >= q05) & (y_t <= q95)))
                cov80s.append(c80)
                cov90s.append(c90)
                cont_rows.append(
                    {
                        "sim": "TNG300-1_ZeroShot",
                        "level": lv,
                        "feature": cname,
                        "t_lb_gyr": float(t_grid[k]),
                        "n_valid": int(v.sum()),
                        "crps_skill": skill,
                        "cov80": c80,
                    }
                )
            cal_rows.append(
                {
                    "sim": "TNG300-1_ZeroShot",
                    "level": lv,
                    "feature": cname,
                    "cov80_mean": float(np.mean(cov80s)),
                    "cov90_mean": float(np.mean(cov90s)),
                }
            )

    # Formation time t50 & Major merger AUROC on TNG300-1
    true_t50 = compute_t50_from_mpb(true_mpb[:, :, 0], t_grid, vm)
    summary_rows = []
    for lv in CROSS_LEVELS:
        s_t50 = compute_t50_from_mpb(samples[lv]["mpb_features"][:, :, :, 0], t_grid, vm[:, None, :])
        t50_crps = float(np.mean(crps_ensemble(s_t50, true_t50)))
        q10, q90 = np.percentile(s_t50, [10, 90], axis=1)
        t50_cov80 = float(np.mean((true_t50 >= q10) & (true_t50 <= q90)))

        # Major merger AUROC in 0-2 Gyr and 0-4 Gyr
        aurocs = {}
        for ke, tag in [(4, "0-2Gyr"), (8, "0-4Gyr")]:
            v = vm[:, ke]
            tf = extract_merger_flags(true_nm[v], true_lmu[v], true_fg[v], 1, ke)["major"].astype(int)
            sf = extract_merger_flags(
                samples[lv]["n_mergers"][v],
                samples[lv]["merger_log_mu"][v],
                samples[lv]["merger_fgas"][v],
                1,
                ke,
            )["major"]
            p = np.mean(sf, axis=1)
            aurocs[tag] = float(roc_auc_score(tf, p)) if tf.sum() >= 5 and (len(tf) - tf.sum()) >= 5 else np.nan

        summary_rows.append(
            {
                "level": lv,
                "t50_crps": t50_crps,
                "t50_cov80": t50_cov80,
                "major_auroc_0_2Gyr": aurocs["0-2Gyr"],
                "major_auroc_0_4Gyr": aurocs["0-4Gyr"],
            }
        )

    cont_df = pd.DataFrame(cont_rows)
    cal_df = pd.DataFrame(cal_rows)
    sum_df = pd.DataFrame(summary_rows)
    cont_df.to_csv(RESULTS_DIR / "tng300_info_gain.csv", index=False)
    cal_df.to_csv(RESULTS_DIR / "tng300_calibration.csv", index=False)
    sum_df.to_csv(RESULTS_DIR / "tng300_summary.csv", index=False)

    print("\n--- TNG300-1 Zero-Shot Calibration ---")
    print(cal_df.to_string(index=False))
    print("\n--- TNG300-1 Zero-Shot Summary ---")
    print(sum_df.to_string(index=False))

    # Plot Fig 5: TNG100-1 In-Domain vs TNG300-1 Zero-Shot Cross-Validation
    in_df = pd.read_csv(RESULTS_DIR / "info_gain_continuous.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    for ax, feat, title in [
        (axes[0], "dlog_mstar", r"(a) $\Delta\log_{10} M_*(t_{\mathrm{lb}})$: TNG100 vs TNG300 Zero-Shot"),
        (axes[1], "f_gas", r"(b) $f_{\mathrm{gas}}(t_{\mathrm{lb}})$: TNG100 vs TNG300 Zero-Shot"),
    ]:
        ax.axhline(0.0, color="#666666", lw=1.0, ls=":")
        for lv, col, mk in [("L1_Basic", "#1f77b4", "o"), ("L2_PopStruct", "#d95f02", "s")]:
            d100 = in_df[(in_df["feature"] == feat) & (in_df["level"] == lv)].sort_values("t_lb_gyr")
            d300 = cont_df[(cont_df["feature"] == feat) & (cont_df["level"] == lv)].sort_values("t_lb_gyr")
            ax.plot(d100["t_lb_gyr"], d100["crps_skill"], color=col, ls="-", marker=mk, ms=4.5, lw=1.9, label=f"{lv.split('_')[0]} TNG100-1 (In-Domain)")
            ax.plot(d300["t_lb_gyr"], d300["crps_skill"], color=col, ls="--", marker=mk, mfc="white", ms=5.0, lw=1.7, label=f"{lv.split('_')[0]} TNG300-1 (Zero-Shot)")
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"Lookback time $t_{\mathrm{lb}}$ [Gyr]")
        ax.set_ylabel("CRPS Skill vs Epoch Prior")
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(fontsize=8.2, frameon=False)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig5_tng300_cross_validation.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_tng300_cross_validation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig5_tng300_cross_validation.pdf'} and .png")


if __name__ == "__main__":
    main()
