#!/usr/bin/env python3
"""Generate publication-quality figures for Conditional Tree-GNN Information Limits."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# Publication typography & clean style
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

LEVEL_STYLE = {
    "L0_Prior": {"label": "L0: Prior ($z_{\\mathrm{obs}}$ only)", "color": "#7f7f7f", "ls": ":", "marker": "x"},
    "L1_Basic": {"label": "L1: Basic ($z, M_*, \\mathrm{sSFR}$)", "color": "#1f77b4", "ls": "--", "marker": "o"},
    "L2_PopStruct": {"label": "L2: +Pop/Struct ($+Z_*, R_e$, colors, $f_{\\mathrm{gas}}$)", "color": "#d95f02", "ls": "-.", "marker": "s"},
    "L3_Env": {"label": "L3: +Env ($+$central/sat, $M_{200}, R/R_{200}, \\rho_5$)", "color": "#1b9e77", "ls": "-", "marker": "^"},
    "L4_Kinematics": {"label": "L4: +Kinematics ($+f_{\\mathrm{disk}}, f_{\\mathrm{bulge}}, j_*$)", "color": "#984ea3", "ls": "-", "marker": "D"},
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {FIG_DIR / (stem + '.pdf')} and .png")


def make_fig1_info_limit_curves() -> None:
    df = pd.read_csv(RESULTS_DIR / "info_gain_continuous.csv")
    panels = [
        ("dlog_mstar", r"(a) Stellar mass history $\Delta\log_{10} M_*(t_{\mathrm{lb}})$"),
        ("f_gas", r"(b) Gas fraction $f_{\mathrm{gas}}(t_{\mathrm{lb}})$"),
        ("log_ssfr", r"(c) Specific SFR $\log_{10}\,\mathrm{sSFR}(t_{\mathrm{lb}})$"),
        ("log_zstar", r"(d) Stellar metallicity $\log_{10}(Z_*/Z_\odot)(t_{\mathrm{lb}})$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for ax, (feat, title) in zip(axes.flat, panels):
        sub = df[df["feature"] == feat]
        ax.axhline(0.0, color="#666666", lw=1.0, ls=":", label="L0: Prior baseline (0)")
        for lv in ["L1_Basic", "L2_PopStruct", "L3_Env", "L4_Kinematics"]:
            d = sub[sub["level"] == lv].sort_values("t_lb_gyr")
            if len(d) == 0:
                continue
            st = LEVEL_STYLE[lv]
            ax.plot(
                d["t_lb_gyr"],
                d["crps_skill"],
                color=st["color"],
                ls=st["ls"],
                marker=st["marker"],
                ms=4.5,
                lw=1.8,
                label=st["label"],
            )
            ax.fill_between(
                d["t_lb_gyr"],
                d["crps_skill_lo"],
                d["crps_skill_hi"],
                color=st["color"],
                alpha=0.14,
                lw=0,
            )
        ax.set_title(title, loc="left", pad=6)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(0.3, 7.2)
        ax.set_ylim(-0.08, 0.85)

    axes[1, 0].set_xlabel(r"Lookback time from $z_{\mathrm{obs}}$, $t_{\mathrm{lb}}$ [Gyr]")
    axes[1, 1].set_xlabel(r"Lookback time from $z_{\mathrm{obs}}$, $t_{\mathrm{lb}}$ [Gyr]")
    axes[0, 0].set_ylabel(r"Information Gain (CRPS Skill vs Prior)")
    axes[1, 0].set_ylabel(r"Information Gain (CRPS Skill vs Prior)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "fig1_info_limit_curves")


def make_fig2_merger_degeneracy() -> None:
    df = pd.read_csv(RESULTS_DIR / "info_gain_mergers.csv")
    cum = df[df["window_type"] == "cumulative"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # (a) Cumulative AUROC for Major & Any mergers across observable levels
    ax = axes[0]
    ax.axhline(0.5, color="#666666", lw=1.0, ls=":", label="Random / Uninformative (0.5)")
    for lv in ["L1_Basic", "L2_PopStruct", "L3_Env", "L4_Kinematics"]:
        d_maj = cum[(cum["level"] == lv) & (cum["merger_type"] == "major")].sort_values("t_mid_gyr")
        d_any = cum[(cum["level"] == lv) & (cum["merger_type"] == "any")].sort_values("t_mid_gyr")
        st = LEVEL_STYLE[lv]
        if len(d_maj):
            ax.plot(
                d_maj["t_mid_gyr"],
                d_maj["auroc"],
                color=st["color"],
                ls="-",
                marker=st["marker"],
                ms=5,
                lw=1.8,
                label=f"{lv.split('_')[0]} Major ($\\mu\\geq 0.25$)",
            )
        if len(d_any):
            ax.plot(
                d_any["t_mid_gyr"],
                d_any["auroc"],
                color=st["color"],
                ls="--",
                marker=st["marker"],
                ms=4,
                lw=1.2,
                alpha=0.75,
                label=f"{lv.split('_')[0]} Any ($\\mu\\geq 0.05$)",
            )
    ax.set_title("(a) Cumulative Merger Detection AUROC vs Lookback Window", loc="left")
    ax.set_xlabel(r"Cumulative lookback window $[0,\, T]$ [Gyr]")
    ax.set_ylabel("Test AUROC")
    ax.set_ylim(0.45, 0.96)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=7.6, ncol=2, frameon=True, framealpha=0.88, edgecolor="none", loc="lower left")

    # (b) Heatmap of AUROC for L3_Env across Merger Type x Cumulative Window
    ax2 = axes[1]
    mtypes = ["major", "minor", "wet", "dry", "any"]
    mlabs = [r"Major ($\mu\geq 0.25$)", r"Minor ($0.05\leq\mu<0.25$)", r"Wet ($f_{\mathrm{gas}}\geq 0.2$)", r"Dry ($f_{\mathrm{gas}}<0.2$)", r"Any ($\mu\geq 0.05$)"]
    wins = ["0-1 Gyr", "0-2 Gyr", "0-3 Gyr", "0-4 Gyr", "0-5 Gyr", "0-6 Gyr", "0-7 Gyr"]
    sub3 = cum[cum["level"] == "L3_Env"]
    mat = np.full((len(mtypes), len(wins)), np.nan)
    for i, mt in enumerate(mtypes):
        for j, wl in enumerate(wins):
            row = sub3[(sub3["merger_type"] == mt) & (sub3["window_label"] == wl)]
            if len(row):
                mat[i, j] = float(row["auroc"].iloc[0])

    im = ax2.imshow(mat, aspect="auto", cmap="viridis", vmin=0.50, vmax=0.85)
    ax2.set_xticks(range(len(wins)))
    ax2.set_xticklabels([w.replace(" Gyr", "") for w in wins])
    ax2.set_yticks(range(len(mtypes)))
    ax2.set_yticklabels(mlabs)
    ax2.set_xlabel(r"Cumulative lookback window [Gyr]")
    ax2.set_title("(b) L3 (+Env) Merger Type × Lookback AUROC Map", loc="left")
    for i in range(len(mtypes)):
        for j in range(len(wins)):
            val = mat[i, j]
            if np.isfinite(val):
                txt_col = "white" if val < 0.68 else "black"
                ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.5)
    cbar = fig.colorbar(im, ax=ax2, pad=0.02)
    cbar.set_label("Test AUROC (0.50 = degenerate)")

    fig.tight_layout()
    save_fig(fig, "fig2_merger_degeneracy_map")


def make_fig3_redshift_and_calibration() -> None:
    zdf = pd.read_csv(RESULTS_DIR / "info_gain_by_redshift.csv")
    cal = pd.read_csv(RESULTS_DIR / "calibration_summary.csv")
    pit = np.load(RESULTS_DIR / "pit_values.npz")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    # (a) Multi-redshift information horizon for L3_Env
    ax = axes[0]
    ax.axhline(0.0, color="#666666", lw=1.0, ls=":")
    z_styles = {
        99: ("$z_{\\mathrm{obs}} = 0.0$ (snap 99)", "#1b9e77", "-", "o"),
        67: ("$z_{\\mathrm{obs}} = 0.5$ (snap 67)", "#d95f02", "--", "s"),
        50: ("$z_{\\mathrm{obs}} = 1.0$ (snap 50)", "#7570b3", "-.", "^"),
    }
    sub = zdf[zdf["level"] == "L3_Env"]
    for snap, (lbl, col, ls, mk) in z_styles.items():
        d = sub[sub["snap"] == snap].sort_values("t_lb_gyr")
        ax.plot(d["t_lb_gyr"], d["crps_skill_mstar"], color=col, ls=ls, marker=mk, ms=5, lw=1.9, label=lbl)
    ax.set_title(r"(a) Multi-Redshift Horizon for $\Delta\log_{10} M_*$ (L3: +Env)", loc="left")
    ax.set_xlabel(r"Lookback time from $z_{\mathrm{obs}}$, $t_{\mathrm{lb}}$ [Gyr]")
    ax.set_ylabel("CRPS Skill vs Epoch Prior")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper right")

    # (b) Posterior calibration (PIT histogram for L3_Env + coverage annotation)
    ax2 = axes[1]
    bins = np.linspace(0.0, 1.0, 11)
    feat_styles = [
        ("dlog_mstar", r"$\Delta\log M_*$", "#1f77b4"),
        ("f_gas", r"$f_{\mathrm{gas}}$", "#d95f02"),
        ("log_ssfr", r"$\log\,\mathrm{sSFR}$", "#1b9e77"),
        ("log_zstar", r"$\log Z_*$", "#7570b3"),
    ]
    ax2.axhline(1.0, color="#444444", lw=1.1, ls="--", label="Ideal uniform PIT")
    for fn, flbl, col in feat_styles:
        vals = pit[f"L3_Env_{fn}"]
        hist, edges = np.histogram(vals, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        c_row = cal[(cal["level"] == "L3_Env") & (cal["feature"] == fn)].iloc[0]
        ax2.plot(
            centers,
            hist,
            color=col,
            lw=1.7,
            marker="o",
            ms=4,
            label=f"{flbl} (80% cov: {c_row['cov80_mean']*100:.1f}%)",
        )
    ax2.set_title("(b) Posterior Calibration (PIT Distribution, L3: +Env)", loc="left")
    ax2.set_xlabel("Probability Integral Transform (PIT)")
    ax2.set_ylabel("Density")
    ax2.set_ylim(0.0, 1.8)
    ax2.grid(alpha=0.25, lw=0.6)
    ax2.legend(fontsize=8.3, frameon=False, loc="upper center")

    fig.tight_layout()
    save_fig(fig, "fig3_redshift_and_calibration")


def make_fig4_example_posteriors() -> None:
    ex = np.load(RESULTS_DIR / "example_posteriors.npz")
    ex_meta = pd.read_csv(RESULTS_DIR / "example_galaxies.csv")
    t_grid = ex["t_grid"]

    n_show = min(4, len(ex_meta))
    # Pick 2 with recent major merger (0, 1) and 2 quiet (3, 4) if available
    pick = [0, 1, 3, 4] if len(ex_meta) >= 5 else list(range(n_show))

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.8), sharex=True, sharey=True)
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for ax, idx, tag in zip(axes.flat, pick, panel_tags):
        row = ex_meta.iloc[idx]
        true_m = ex["true_mpb"][idx, :, 0]
        true_nm = ex["true_nm"][idx]
        true_lmu = ex["true_lmu"][idx]

        # L0_Prior 16-84% band
        pr_m = ex["L0_Prior_mpb"][idx, :, :, 0]
        pr_lo, pr_hi = np.percentile(pr_m, [16, 84], axis=0)
        ax.fill_between(t_grid, pr_lo, pr_hi, color="#bbbbbb", alpha=0.35, label="L0: Prior (16–84%)")

        # L3_Env 5-95% and 16-84% bands + median
        l3_m = ex["L3_Env_mpb"][idx, :, :, 0]
        l3_05, l3_16, l3_50, l3_84, l3_95 = np.percentile(l3_m, [5, 16, 50, 84, 95], axis=0)
        ax.fill_between(t_grid, l3_05, l3_95, color="#1b9e77", alpha=0.14, label="L3: +Env (5–95%)")
        ax.fill_between(t_grid, l3_16, l3_84, color="#1b9e77", alpha=0.32, label="L3: +Env (16–84%)")
        ax.plot(t_grid, l3_50, color="#1b9e77", lw=1.8, ls="--", label="L3 posterior median")

        # True TNG100-1 track
        ax.plot(t_grid, true_m, color="#111111", lw=2.2, label="True TNG100-1 MPB")

        # Mark true major mergers (mu >= 0.25) on the true track
        maj_steps = [
            k for k in range(1, len(t_grid))
            if true_nm[k] > 0 and np.any(true_lmu[k, : true_nm[k]] >= np.log10(0.25))
        ]
        if maj_steps:
            ax.scatter(
                t_grid[maj_steps],
                true_m[maj_steps],
                color="#e41a1c",
                s=55,
                zorder=6,
                marker="*",
                label="True major merger ($\\mu\\geq 0.25$)",
            )

        # Annotate predicted probability of major merger within 0-3 Gyr
        l3_nm = ex["L3_Env_nm"][idx, :, 1:7]
        l3_lmu = ex["L3_Env_lmu"][idx, :, 1:7, :]
        slot_idx = np.arange(l3_lmu.shape[-1])
        p_maj_3 = float(np.mean(np.any((l3_nm[..., None] > slot_idx) & (l3_lmu >= np.log10(0.25)), axis=(-2, -1))))

        status = "Central" if row["is_central"] == 1 else "Satellite"
        ax.set_title(
            f"{tag} Subfind {int(row['subfind_id'])} ({status}, $\\log M_*={row['log_mstar']:.2f}$, "
            f"$\\log\\mathrm{{sSFR}}={row['log_ssfr']:.1f}$)",
            loc="left",
            fontsize=9.2,
        )
        ax.text(
            0.03,
            0.06,
            f"$P_{{\\mathrm{{L3}}}}(\\mathrm{{Major\\,<3\\,Gyr}})={p_maj_3:.2f}$",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.85),
        )
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(0.0, 7.0)
        ax.set_ylim(-2.2, 0.25)

    axes[1, 0].set_xlabel(r"Lookback time $t_{\mathrm{lb}}$ [Gyr]")
    axes[1, 1].set_xlabel(r"Lookback time $t_{\mathrm{lb}}$ [Gyr]")
    axes[0, 0].set_ylabel(r"$\log_{10}(M_*(t_{\mathrm{lb}}) / M_*(0))$")
    axes[1, 0].set_ylabel(r"$\log_{10}(M_*(t_{\mathrm{lb}}) / M_*(0))$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig4_posterior_tree_examples")


def main() -> None:
    print("Generating publication figures...")
    make_fig1_info_limit_curves()
    make_fig2_merger_degeneracy()
    make_fig3_redshift_and_calibration()
    make_fig4_example_posteriors()
    print("All figures generated successfully.")


if __name__ == "__main__":
    main()
