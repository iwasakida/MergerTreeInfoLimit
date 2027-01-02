#!/usr/bin/env python3
"""Generate publication-quality figures (fig_ext1 through fig_ext4) for the 4 MergerTreeInfoLimit extensions."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "v2"
FIG_DIR = ROOT / "figures"

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig_ext1_multiz() -> None:
    df_cal = pd.read_csv(RESULTS_DIR / "ext1_multiz_calibration.csv")
    df_curv = pd.read_csv(RESULTS_DIR / "ext1_multiz_curves.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # (a) 80% CI coverage across 0 <= z <= 3 (seen vs unseen redshifts)
    ax = axes[0]
    ax.axhspan(0.75, 0.85, color="#e0e0e0", alpha=0.55, label="Nominal 80% ± 5%")
    ax.axhline(0.80, color="#444444", ls="--", lw=1.0)
    for lv, col, label in [
        ("L1_Basic", "#1f77b4", "L1: Basic"),
        ("L2_PopStruct", "#d95f02", "L2: +Pop/Struct"),
        ("L3_Env", "#1b9e77", "L3: +Env"),
    ]:
        sub = df_cal[df_cal["level"] == lv].sort_values("z_obs")
        seen = sub[sub["split_type"] == "test"]
        unseen = sub[sub["split_type"] == "unseen_z"]
        ax.plot(seen["z_obs"], seen["dlog_mstar_cov80"], color=col, lw=1.8, marker="o", ms=6, label=f"{label} (seen z)")
        ax.scatter(
            unseen["z_obs"], unseen["dlog_mstar_cov80"],
            color=col, marker="*", s=130, edgecolor="black", linewidth=0.7, zorder=5,
            label=f"{label} (unseen z)" if lv == "L2_PopStruct" else None,
        )
    ax.set_xlabel(r"Observation redshift $z_{\mathrm{obs}}$")
    ax.set_ylabel(r"Empirical 80% CI Coverage ($\Delta\log M_*$)")
    ax.set_ylim(0.58, 0.96)
    ax.set_title("(a) Continuous-z Calibration (Seen vs Unseen z)", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower left", fontsize=7.8)

    # (b) Information horizon curves across z_obs = 0..3 (L2_PopStruct)
    ax = axes[1]
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0)
    sub_c = df_curv[(df_curv["level"] == "L2_PopStruct") & (df_curv["feature"] == "dlog_mstar")]
    z_list = sorted(sub_c["z_obs"].unique())
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(z_list)))
    for col, zv in zip(cmap, z_list):
        d = sub_c[sub_c["z_obs"] == zv].sort_values("t_lb_gyr")
        is_unseen = d["split_type"].iloc[0] == "unseen_z"
        ls = "--" if is_unseen else "-"
        mk = "^" if is_unseen else "o"
        tag = f"z={zv:.2f}" + (" (unseen)" if is_unseen else "")
        ax.plot(d["t_lb_gyr"], d["crps_skill"], color=col, ls=ls, marker=mk, ms=4.2, lw=1.7, label=tag)
    ax.set_xlabel(r"Lookback time $t_{\mathrm{lb}}$ [Gyr]")
    ax.set_ylabel(r"$\Delta\log M_*$ CRPS Skill vs Same-$z$ Prior")
    ax.set_ylim(-0.02, 0.72)
    ax.set_title(r"(b) Info Horizon across $0 \leq z_{\mathrm{obs}} \leq 3$ (L2)", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, ncol=2, fontsize=7.2, loc="upper right")

    # (c) Formation time t50 CRPS & Major Merger AUROC vs z_obs
    ax = axes[2]
    sub_l2 = df_cal[df_cal["level"] == "L2_PopStruct"].sort_values("z_obs")
    sub_l0 = df_cal[df_cal["level"] == "L0_Prior"].sort_values("z_obs")
    ax.plot(sub_l0["z_obs"], sub_l0["t50_crps"], color="#777777", ls=":", marker="s", ms=5, lw=1.5, label=r"$t_{50}$ CRPS (L0 Prior)")
    ax.plot(sub_l2["z_obs"], sub_l2["t50_crps"], color="#d95f02", ls="-", marker="o", ms=5.5, lw=1.9, label=r"$t_{50}$ CRPS (L2)")
    unseen_l2 = sub_l2[sub_l2["split_type"] == "unseen_z"]
    ax.scatter(unseen_l2["z_obs"], unseen_l2["t50_crps"], color="#d95f02", marker="*", s=130, edgecolor="black", lw=0.7, zorder=5)
    ax.set_xlabel(r"Observation redshift $z_{\mathrm{obs}}$")
    ax.set_ylabel(r"$t_{50}$ CRPS [Gyr]", color="#d95f02")
    ax.grid(alpha=0.25, lw=0.6)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    valid_a = sub_l2.dropna(subset=["major_auroc_0_1p5gyr"])
    ax2.plot(valid_a["z_obs"], valid_a["major_auroc_0_1p5gyr"], color="#7570b3", ls="-.", marker="D", ms=4.8, lw=1.7, label="Major AUROC (0–1.5 Gyr)")
    ax2.set_ylabel("Major Merger AUROC (0–1.5 Gyr)", color="#7570b3")
    ax2.set_ylim(0.50, 0.96)
    ax.set_title("(c) Assembly Time & Major Merger vs z", loc="left")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.6, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext1_multiz_calibration.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_ext1_multiz_calibration.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ext1_multiz_calibration.pdf/.png")


def make_fig_ext2_wet_dry() -> None:
    df_wd = pd.read_csv(RESULTS_DIR / "ext2_wet_dry_constraints.csv")
    df_rel = pd.read_csv(RESULTS_DIR / "ext2_wet_dry_reliability.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))

    # (a) Constraint ladder in 0-3 Gyr window
    ax = axes[0]
    order = [
        ("L0_Prior", "L0: Prior"),
        ("L0_MstarOnly", "L0 + M*"),
        ("L1_Basic", "L1 (+SFR)"),
        ("L1_plus_Z", "L1 + Z*"),
        ("L1_plus_Color", "L1 + Color"),
        ("L1_plus_Re", "L1 + Re"),
        ("L1_plus_Env", "L1 + Env"),
        ("L1_plus_fgas", "L1 + f_gas"),
        ("L2_PopStruct", "L2: Full Pop"),
        ("L3_Env", "L3: +Env"),
    ]
    sub = df_wd[df_wd["window"] == "0-3Gyr"].set_index("level")
    labels, aurocs, colors = [], [], []
    palette = {
        "L0_Prior": "#999999",
        "L0_MstarOnly": "#6baed6",
        "L1_Basic": "#1f77b4",
        "L1_plus_Z": "#e6550d",
        "L1_plus_Color": "#d62728",
        "L1_plus_Re": "#9467bd",
        "L1_plus_Env": "#2ca02c",
        "L1_plus_fgas": "#17becf",
        "L2_PopStruct": "#d95f02",
        "L3_Env": "#1b9e77",
    }
    for k, lbl in order:
        if k in sub.index:
            labels.append(lbl)
            aurocs.append(float(sub.loc[k, "auroc"]))
            colors.append(palette[k])
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, aurocs, color=colors, edgecolor="black", linewidth=0.5, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.48, min(1.0, max(aurocs) + 0.08))
    ax.axvline(0.5, color="#555555", ls=":", lw=1.0)
    for b, val in zip(bars, aurocs):
        ax.text(val + 0.006, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.0)
    ax.set_xlabel(r"Wet vs Dry AUROC ($f_{\mathrm{gas,pair}} \geq 0.90$, 0–3 Gyr)")
    ax.set_title("(a) Observable Constraints on Wet/Dry", loc="left")
    ax.grid(axis="x", alpha=0.25, lw=0.6)

    # (b) Wet/Dry AUROC across lookback time windows
    ax = axes[1]
    win_order = ["0-1Gyr", "1-2Gyr", "2-4Gyr", "4-7Gyr"]
    x_w = np.arange(len(win_order))
    for lv, col, mk, lbl in [
        ("L0_MstarOnly", "#888888", "s", "M* only"),
        ("L1_Basic", "#1f77b4", "o", "L1 (+SFR)"),
        ("L1_plus_Z", "#e6550d", "^", "L1 + Z*"),
        ("L1_plus_Color", "#d62728", "D", "L1 + Color"),
        ("L2_PopStruct", "#1b9e77", "P", "L2: Full Pop"),
    ]:
        s = df_wd[(df_wd["level"] == lv) & (df_wd["window"].isin(win_order))].set_index("window")
        vals = [float(s.loc[w, "auroc"]) if w in s.index else np.nan for w in win_order]
        ax.plot(x_w, vals, color=col, marker=mk, ms=5.5, lw=1.9, label=lbl)
    ax.set_xticks(x_w)
    ax.set_xticklabels(win_order)
    ax.set_xlabel("Lookback time window")
    ax.set_ylabel("Wet vs Dry AUROC")
    ax.set_ylim(0.50, 0.98)
    ax.set_title("(b) Wet/Dry Horizon vs Lookback Time", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower left", fontsize=8.0)

    # (c) Wet/Dry Reliability Diagram (0-3 Gyr)
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#444444", ls="--", lw=1.1, label="Perfect calibration")
    for lv, col, mk, lbl in [
        ("L1_Basic", "#1f77b4", "o", "L1 (+SFR)"),
        ("L1_plus_Color", "#d62728", "D", "L1 + Color"),
        ("L2_PopStruct", "#1b9e77", "s", "L2: Full Pop"),
    ]:
        rsub = df_rel[df_rel["level"] == lv].sort_values("pred_prob")
        ece_val = float(df_wd[(df_wd["window"] == "0-3Gyr") & (df_wd["level"] == lv)]["ece"].iloc[0])
        ax.plot(rsub["pred_prob"], rsub["emp_freq"], color=col, marker=mk, ms=5.5, lw=1.8, label=f"{lbl} (ECE={ece_val:.3f})")
    ax.set_xlabel(r"Predicted $P(\mathrm{wet} \mid \mathrm{merger}, x_{\mathrm{obs}})$")
    ax.set_ylabel("Empirical Wet Merger Frequency")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("(c) Wet/Dry Posterior Reliability", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext2_wet_dry_constraints.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_ext2_wet_dry_constraints.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ext2_wet_dry_constraints.pdf/.png")


def make_fig_ext3_entropy_map() -> None:
    df_map = pd.read_csv(RESULTS_DIR / "ext3_entropy_reduction_map.csv")
    df_hor = pd.read_csv(RESULTS_DIR / "ext3_info_horizon.csv")

    win_order = ["0-1Gyr", "1-2Gyr", "2-3Gyr", "3-4Gyr", "4-5Gyr", "5-6Gyr", "6-7Gyr"]
    mu_order = ["Minor_0.05-0.10", "Interm_0.10-0.25", "Major_0.25-1.00"]
    mu_labels = [r"Minor ($0.05\text{–}0.10$)", r"Interm ($0.10\text{–}0.25$)", r"Major ($\geq 0.25$)"]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.8))

    def pivot_grid(level: str, col: str, branch: str = "all") -> np.ndarray:
        sub = df_map[(df_map["level"] == level) & (df_map["branch_type"] == branch)]
        mat = np.full((len(mu_order), len(win_order)), np.nan)
        for i, m in enumerate(mu_order):
            for j, w in enumerate(win_order):
                r = sub[(sub["mu_bin"] == m) & (sub["window"] == w)]
                if len(r) > 0:
                    mat[i, j] = float(r[col].iloc[0])
        return mat

    # (a) L1_Basic relative entropy reduction (%) vs L0_Prior + 5% horizon contour
    ax = axes[0, 0]
    mat_l1 = pivot_grid("L1_Basic", "rel_delta_h", "all") * 100.0
    im0 = ax.imshow(mat_l1, aspect="auto", cmap="YlGnBu", vmin=0, vmax=max(20.0, np.nanmax(mat_l1)))
    for i in range(len(mu_order)):
        for j in range(len(win_order)):
            v = mat_l1[i, j]
            if np.isfinite(v):
                txt_col = "white" if v > 0.55 * max(20.0, np.nanmax(mat_l1)) else "black"
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if v >= 5.0 else "normal")
    ax.set_xticks(range(len(win_order)))
    ax.set_xticklabels([w.replace("Gyr", "") for w in win_order], fontsize=8.5)
    ax.set_yticks(range(len(mu_order)))
    ax.set_yticklabels(mu_labels, fontsize=8.8)
    ax.set_xlabel("Lookback window [Gyr]")
    ax.set_title(r"(a) L1 ($z, M_*, \mathrm{SFR}$): $\Delta H / H_{\mathrm{prior}}$ (%)", loc="left")
    plt.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)

    # (b) L2_PopStruct relative entropy reduction (%)
    ax = axes[0, 1]
    mat_l2 = pivot_grid("L2_PopStruct", "rel_delta_h", "all") * 100.0
    vmax_l2 = max(30.0, np.nanmax(mat_l2))
    im1 = ax.imshow(mat_l2, aspect="auto", cmap="YlGnBu", vmin=0, vmax=vmax_l2)
    for i in range(len(mu_order)):
        for j in range(len(win_order)):
            v = mat_l2[i, j]
            if np.isfinite(v):
                txt_col = "white" if v > 0.55 * vmax_l2 else "black"
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if v >= 5.0 else "normal")
    ax.set_xticks(range(len(win_order)))
    ax.set_xticklabels([w.replace("Gyr", "") for w in win_order], fontsize=8.5)
    ax.set_yticks(range(len(mu_order)))
    ax.set_yticklabels(mu_labels, fontsize=8.8)
    ax.set_xlabel("Lookback window [Gyr]")
    ax.set_title(r"(b) L2 (+Pop/Struct): $\Delta H / H_{\mathrm{prior}}$ (%)", loc="left")
    plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)

    # (c) Marginal gain summary by single observable (All, Wet, Dry branches)
    ax = axes[0, 2]
    singles = [
        ("L1_plus_Z", "+Z*"),
        ("L1_plus_Re", "+Re"),
        ("L1_plus_Env", "+Env"),
        ("L1_plus_Color", "+Color"),
        ("L1_plus_fgas", "+f_gas"),
    ]
    x = np.arange(len(singles))
    w_bar = 0.25
    for idx_b, (btype, bcol, blbl) in enumerate([("all", "#1f77b4", "All"), ("wet", "#17becf", "Wet"), ("dry", "#d62728", "Dry")]):
        vals = []
        for lv, _ in singles:
            s = df_map[(df_map["level"] == lv) & (df_map["branch_type"] == btype) & (df_map["mu_bin"] == "Minor_0.05-0.10") & (df_map["t_mid_gyr"] <= 3.5)]
            vals.append(float(s["marginal_delta_h_vs_L1"].mean()) * 1000.0)  # millibits
        ax.bar(x + (idx_b - 1) * w_bar, vals, width=w_bar, color=bcol, edgecolor="black", lw=0.4, label=blbl)
    ax.axhline(0.0, color="#444444", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in singles], fontsize=9.0)
    ax.set_ylabel(r"Mean $\Delta(\Delta H)$ over L1 [millibits]")
    ax.set_title("(c) Single-Obs Gain (Minor, 0–4 Gyr)", loc="left")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8.2)

    # (d)-(f) Marginal entropy reduction maps (millibits) for +Z*, +Re, +Env
    panels_bottom = [
        (axes[1, 0], "L1_plus_Z", r"(d) Marginal Gain $+Z_*$ over L1 [mbits]"),
        (axes[1, 1], "L1_plus_Re", r"(e) Marginal Gain $+R_e$ over L1 [mbits]"),
        (axes[1, 2], "L1_plus_Env", r"(f) Marginal Gain $+\mathrm{Env}$ over L1 [mbits]"),
    ]
    all_m = [pivot_grid(lv, "marginal_delta_h_vs_L1", "all") * 1000.0 for _, lv, _ in panels_bottom]
    vlim = max(15.0, float(np.nanmax(np.abs(np.concatenate([m.ravel() for m in all_m])))))

    for (ax, lv, title), mat in zip(panels_bottom, all_m):
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vlim * 0.5, vmax=vlim)
        for i in range(len(mu_order)):
            for j in range(len(win_order)):
                v = mat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8.0, color="black")
        ax.set_xticks(range(len(win_order)))
        ax.set_xticklabels([w.replace("Gyr", "") for w in win_order], fontsize=8.5)
        ax.set_yticks(range(len(mu_order)))
        ax.set_yticklabels(mu_labels, fontsize=8.8)
        ax.set_xlabel("Lookback window [Gyr]")
        ax.set_title(title, loc="left")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext3_entropy_reduction_map.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_ext3_entropy_reduction_map.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ext3_entropy_reduction_map.pdf/.png")


def make_fig_ext4_cross_sim() -> None:
    df_mt = pd.read_csv(RESULTS_DIR / "ext4_cross_sim_merger_time.csv")
    df_wd = pd.read_csv(RESULTS_DIR / "ext4_cross_sim_wet_dry.csv")
    df_rel = pd.read_csv(RESULTS_DIR / "ext4_cross_sim_wet_dry_reliability.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6))
    sim_order = ["TNG100-1 (In-Domain)", "TNG300-1", "EAGLE", "Illustris-1", "CAMELS-SIMBA", "CAMELS-Astrid"]
    sim_colors = {
        "TNG100-1 (In-Domain)": "#222222",
        "TNG300-1": "#1f77b4",
        "EAGLE": "#e7298a",
        "Illustris-1": "#7570b3",
        "CAMELS-SIMBA": "#d95f02",
        "CAMELS-Astrid": "#1b9e77",
    }
    sim_markers = {
        "TNG100-1 (In-Domain)": "o",
        "TNG300-1": "s",
        "EAGLE": "D",
        "Illustris-1": "^",
        "CAMELS-SIMBA": "v",
        "CAMELS-Astrid": "P",
    }
    sim_ls = {
        "TNG100-1 (In-Domain)": "-",
        "TNG300-1": "--",
        "EAGLE": "-",
        "Illustris-1": "-.",
        "CAMELS-SIMBA": "-",
        "CAMELS-Astrid": ":",
    }
    present_sims = [s for s in sim_order if s in df_mt["sim"].unique()]

    # (a) Merger-time 80% CI coverage by simulation & mass ratio (L2_Phys, All_z)
    ax = axes[0]
    ax.axhspan(0.75, 0.85, color="#e0e0e0", alpha=0.55)
    ax.axhline(0.80, color="#444444", ls="--", lw=1.0)
    sub_mt = df_mt[(df_mt["level"] == "L2_Phys") & (df_mt["z_bin"] == "All_z")]
    x = np.arange(len(present_sims))
    w = 0.36
    for idx_m, (mbin, mlbl, hatch) in enumerate([("Minor_0.05-0.25", r"Minor ($0.05\text{–}0.25$)", ""), ("Major_mu>=0.25", r"Major ($\geq 0.25$)", "//")]):
        vals = []
        for s in present_sims:
            r = sub_mt[(sub_mt["sim"] == s) & (sub_mt["mu_bin"] == mbin)]
            vals.append(float(r["t_merge_cov80"].iloc[0]) if len(r) > 0 else np.nan)
        bars = ax.bar(
            x + (idx_m - 0.5) * w, vals, width=w,
            color=[sim_colors[s] for s in present_sims], alpha=0.88 if idx_m == 0 else 0.55,
            edgecolor="black", lw=0.6, hatch=hatch, label=mlbl,
        )
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" (In-Domain)", "\n(In-Dom)").replace("CAMELS-", "") for s in present_sims], fontsize=8.0)
    ax.set_ylim(0.40, 1.05)
    ax.set_ylabel(r"Merger-Time 80% CI Coverage")
    ax.set_title("(a) Zero-Shot Merger-Time Coverage", loc="left")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#cccccc", loc="lower left", fontsize=8.0)

    # (b) Merger-time estimation bias (Gyr) by simulation & redshift
    ax = axes[1]
    ax.axhline(0.0, color="#444444", ls="--", lw=1.0)
    sub_b = df_mt[(df_mt["level"] == "L2_Phys") & (df_mt["mu_bin"] == "All_mu>=0.05")]
    z_order = ["Low_z (z<0.75)", "Mid_z (0.75<=z<1.5)", "High_z (z>=1.5)"]
    z_labels = [r"$z < 0.75$", r"$0.75 \leq z < 1.5$", r"$z \geq 1.5$"]
    xz = np.arange(len(z_order))
    for s in present_sims:
        vals = []
        for zb in z_order:
            r = sub_b[(sub_b["sim"] == s) & (sub_b["z_bin"] == zb)]
            vals.append(float(r["t_merge_bias_gyr"].iloc[0]) if len(r) > 0 else np.nan)
        ax.plot(
            xz, vals,
            color=sim_colors[s], marker=sim_markers[s], ls=sim_ls[s],
            ms=5.8, lw=1.9, label=s.replace("CAMELS-", ""),
        )
    ax.set_xticks(xz)
    ax.set_xticklabels(z_labels)
    ax.set_xlabel("Redshift bin")
    ax.set_ylabel(r"Merger-Time Bias $\mathbb{E}[\hat{t}_{\mathrm{merge}} - t_{\mathrm{true}}]$ [Gyr]")
    ax.set_title("(b) Merger-Time Bias Across Physics Models", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=7.6, loc="best")

    # (c) Zero-shot Wet/Dry predicted probability vs empirical frequency
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#444444", ls="--", lw=1.1, label="Ideal calibration")
    sub_wd_all = df_wd[(df_wd["level"] == "L2_Phys") & (df_wd["z_bin"] == "All_z")].set_index("sim")
    for s in present_sims:
        rsub = df_rel[df_rel["sim"] == s].sort_values("pred_prob")
        if len(rsub) == 0:
            continue
        ece = float(sub_wd_all.loc[s, "ece"]) if s in sub_wd_all.index else np.nan
        ax.plot(
            rsub["pred_prob"], rsub["emp_freq"],
            color=sim_colors[s], marker=sim_markers[s], ls=sim_ls[s],
            ms=5.0, lw=1.8,
            label=f"{s.replace('CAMELS-', '').replace(' (In-Domain)', '')} (ECE={ece:.2f})",
        )
    ax.set_xlabel(r"Predicted $P(\mathrm{wet} \mid \mathrm{merger})$ (TNG-trained)")
    ax.set_ylabel("Empirical Wet Merger Frequency")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("(c) Cross-Sim Wet/Dry Reliability", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext4_cross_sim_validation.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_ext4_cross_sim_validation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ext4_cross_sim_validation.pdf/.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig_ext1_multiz()
    make_fig_ext2_wet_dry()
    make_fig_ext3_entropy_map()
    make_fig_ext4_cross_sim()
    print("All 4 extension figures generated successfully!")


if __name__ == "__main__":
    main()
