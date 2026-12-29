#!/usr/bin/env python3
"""Extension 5: Realistic Survey Noise Propagation (SDSS/DESI & JWST) + Real SDSS/MaNGA Application.

Part A: Mock-survey observational noise propagation on TNG100-1 (test + unseen_z, 0 <= z <= 3)
  - Compares Noise-Free vs. SDSS/DESI noise vs. JWST noise (naive vs. Monte Carlo error propagation)
  - Quantifies coverage restoration and information-horizon shift under realistic measurement errors.

Part B: Direct application to real SDSS DR10 + SDSS-IV MaNGA galaxies (N = 2,000 real galaxies)
  - Computes physical R_e [kpc] from re_arcsec and z using Planck 2015 angular diameter distance
  - Runs L1_plus_Re (z_obs, log_mstar, log_ssfr, log_re_kpc) with Monte Carlo error propagation
  - Maps inferred formation time t50, P(Major < 3 Gyr), and P(Wet | Merger) across the real
    M* - sSFR plane (Star-Forming Main Sequence vs. Green Valley vs. Quiescent sequence).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from importlib import import_module
from src.tree_gnn_v2 import ConditionalTreeGNNv2

mod25 = import_module("25_evaluate_extensions")
crps_ensemble = mod25.crps_ensemble
compute_t50 = mod25.compute_t50
extract_window_event = mod25.extract_window_event

DERIVED_DIR = ROOT / "data" / "derived"
RESULTS_DIR = ROOT / "results" / "v2"
MODELS_DIR = RESULTS_DIR / "models"
FIG_DIR = ROOT / "figures"

H0 = 67.74
OMEGA_M = 0.3089
OMEGA_L = 0.6911
C_KMS = 299792.458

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


def cosmic_age_gyr(z: float) -> float:
    t_h = 977.7922216731282 / H0
    val, _ = quad(lambda zp: 1.0 / ((1.0 + zp) * np.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_L)), z, np.inf)
    return float(t_h * val)


def kpc_per_arcsec(z: float) -> float:
    """Physical kpc per arcsecond at redshift z (flat Planck 2015 LCDM)."""
    dc_mpc, _ = quad(lambda zp: (C_KMS / H0) / np.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_L), 0.0, z)
    da_kpc = (dc_mpc * 1000.0) / (1.0 + z)
    return float(da_kpc * (np.pi / (180.0 * 3600.0)))


def load_model(level_name: str, device: torch.device):
    ckpt = torch.load(MODELS_DIR / f"{level_name}.pt", map_location=device, weights_only=False)
    model = ConditionalTreeGNNv2(
        obs_dim=len(ckpt["obs_cols"]),
        hidden_dim=ckpt["hidden_dim"],
        n_gnn_layers=ckpt["n_gnn_layers"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def sample_mc_noisy(
    model: ConditionalTreeGNNv2,
    ckpt: dict,
    obs_raw: np.ndarray,
    z_obs: np.ndarray,
    age_obs: np.ndarray,
    t_grid: np.ndarray,
    noise_sigma: np.ndarray | None,
    mc_draws: int,
    trees_per_draw: int,
    device: torch.device,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Sample mc_draws * trees_per_draw posterior trees per galaxy with optional MC noise propagation."""
    rng = np.random.default_rng(seed)
    n_gal = len(obs_raw)
    obs_cols = ckpt["obs_cols"]
    z_col_idx = obs_cols.index("z_obs") if "z_obs" in obs_cols else None

    mpb_mean = torch.tensor(ckpt["mpb_mean"], dtype=torch.float32, device=device)
    mpb_std = torch.tensor(ckpt["mpb_std"], dtype=torch.float32, device=device)
    t_grid_t = torch.tensor(t_grid, dtype=torch.float32, device=device)

    all_mpb, all_nm, all_lmu, all_fgp = [], [], [], []
    torch.manual_seed(seed)

    for d_i in range(mc_draws):
        if noise_sigma is not None:
            pert = obs_raw + rng.normal(0.0, noise_sigma[None, :], size=obs_raw.shape).astype(np.float32)
            if z_col_idx is not None:
                pert[:, z_col_idx] = np.clip(pert[:, z_col_idx], 0.0, 3.5)
                z_use = pert[:, z_col_idx]
            else:
                z_use = z_obs
        else:
            pert = obs_raw
            z_use = z_obs

        obs_norm = (pert - ckpt["obs_mean"]) / ckpt["obs_std"]
        o_mpb, o_nm, o_lmu, o_fgp = [], [], [], []
        bsz = 128
        for start in range(0, n_gal, bsz):
            ox = torch.tensor(obs_norm[start : start + bsz], dtype=torch.float32, device=device)
            zo = torch.tensor(z_use[start : start + bsz], dtype=torch.float32, device=device)
            ao = torch.tensor(age_obs[start : start + bsz], dtype=torch.float32, device=device)
            res = model.sample_trees(ox, zo, ao, t_grid_t, mpb_mean, mpb_std, n_samples=trees_per_draw)
            o_mpb.append(res["mpb_features"].cpu().numpy())
            o_nm.append(res["n_mergers"].cpu().numpy())
            o_lmu.append(res["merger_log_mu"].cpu().numpy())
            o_fgp.append(res["merger_fgas_pair"].cpu().numpy())
        all_mpb.append(np.concatenate(o_mpb, axis=0))
        all_nm.append(np.concatenate(o_nm, axis=0))
        all_lmu.append(np.concatenate(o_lmu, axis=0))
        all_fgp.append(np.concatenate(o_fgp, axis=0))

    return {
        "mpb_features": np.concatenate(all_mpb, axis=1),
        "n_mergers": np.concatenate(all_nm, axis=1),
        "merger_log_mu": np.concatenate(all_lmu, axis=1),
        "merger_fgas_pair": np.concatenate(all_fgp, axis=1),
    }


def run_part_a_noise_propagation(device: torch.device) -> pd.DataFrame:
    print("=== Part A: Realistic Survey Noise Propagation (SDSS/DESI & JWST) ===", flush=True)
    meta = pd.read_parquet(DERIVED_DIR / "v2_multiz_metadata.parquet")
    npz = np.load(DERIVED_DIR / "v2_multiz_trees.npz")
    t_grid = npz["t_grid"]

    test_idx = np.where(meta["split"].to_numpy() == "test")[0]
    meta_t = meta.iloc[test_idx].reset_index(drop=True)
    vm_t = npz["valid_mask"][test_idx]
    mpb_t = npz["mpb_features"][test_idx]
    nm_t = npz["n_mergers"][test_idx]
    lmu_t = npz["merger_log_mu"][test_idx]
    fgp_t = npz["merger_fgas_pair"][test_idx]
    t50_true = compute_t50(mpb_t[:, :, 0], t_grid, vm_t)

    model, ckpt = load_model("L2_PopStruct", device)
    obs_cols = ckpt["obs_cols"]
    # ['z_obs', 'log_mstar', 'log_ssfr', 'log_zstar', 'log_re_kpc', 'color_gr', 'color_ub', 'color_ri', 'f_gas']
    obs_clean = meta_t[obs_cols].to_numpy(dtype=np.float32)
    z_clean = meta_t["z_obs"].to_numpy(dtype=np.float32)
    age_clean = meta_t["age_obs_gyr"].to_numpy(dtype=np.float32)

    # Prior baseline from cached samples
    prior_z = np.load(RESULTS_DIR / "samples_cache" / "L0_Prior.npz")
    eval_mask = meta["split"].isin(["test", "unseen_z"]).to_numpy()
    sub_test = (meta.loc[eval_mask, "split"].to_numpy() == "test")
    prior_mpb = prior_z["mpb_features"][sub_test]

    # Realistic 1-sigma measurement uncertainties per feature
    sigma_map_sdss = {
        "z_obs": 0.0005, "log_mstar": 0.10, "log_ssfr": 0.20, "log_zstar": 0.12,
        "log_re_kpc": 0.05, "color_gr": 0.03, "color_ub": 0.05, "color_ri": 0.03, "f_gas": 0.08,
    }
    sigma_map_jwst = {
        "z_obs": 0.03, "log_mstar": 0.15, "log_ssfr": 0.30, "log_zstar": 0.20,
        "log_re_kpc": 0.08, "color_gr": 0.05, "color_ub": 0.08, "color_ri": 0.05, "f_gas": 0.12,
    }
    sig_sdss = np.array([sigma_map_sdss[c] for c in obs_cols], dtype=np.float32)
    sig_jwst = np.array([sigma_map_jwst[c] for c in obs_cols], dtype=np.float32)

    rng = np.random.default_rng(101)
    obs_noisy_sdss = obs_clean + rng.normal(0.0, sig_sdss[None, :], size=obs_clean.shape).astype(np.float32)
    obs_noisy_sdss[:, 0] = np.clip(obs_noisy_sdss[:, 0], 0.0, 3.5)
    obs_noisy_jwst = obs_clean + rng.normal(0.0, sig_jwst[None, :], size=obs_clean.shape).astype(np.float32)
    obs_noisy_jwst[:, 0] = np.clip(obs_noisy_jwst[:, 0], 0.0, 3.5)

    scenarios = [
        ("Noise-Free (Ideal)", obs_clean, None, 1, 64),
        ("SDSS/DESI (Naive)", obs_noisy_sdss, None, 1, 64),
        ("SDSS/DESI (MC Prop.)", obs_noisy_sdss, sig_sdss, 16, 4),
        ("JWST (Naive)", obs_noisy_jwst, None, 1, 64),
        ("JWST (MC Prop.)", obs_noisy_jwst, sig_jwst, 16, 4),
    ]

    curve_rows = []
    sum_rows = []
    for name, o_in, mc_sig, n_draw, n_tree in scenarios:
        print(f"  Running scenario: {name}...", flush=True)
        res = sample_mc_noisy(model, ckpt, o_in, o_in[:, 0], age_clean, t_grid, mc_sig, n_draw, n_tree, device)
        s_mpb = res["mpb_features"]
        cov80_m, skill_m = [], []
        for k in range(1, len(t_grid)):
            v = vm_t[:, k]
            if v.sum() < 30:
                continue
            yt = mpb_t[v, k, 0]
            slv = s_mpb[v, :, k, 0]
            spr = prior_mpb[v, :, k, 0]
            skill = float(1.0 - np.mean(crps_ensemble(slv, yt)) / max(np.mean(crps_ensemble(spr, yt)), 1e-8))
            q10, q90 = np.percentile(slv, [10, 90], axis=1)
            c80 = float(np.mean((yt >= q10) & (yt <= q90)))
            cov80_m.append(c80)
            skill_m.append(skill)
            curve_rows.append({"scenario": name, "t_lb_gyr": float(t_grid[k]), "crps_skill": skill, "cov80": c80})

        t50_s = compute_t50(s_mpb[:, :, :, 0], t_grid, vm_t[:, None, :])
        t50_crps = float(np.mean(crps_ensemble(t50_s, t50_true)))
        q10, q90 = np.percentile(t50_s, [10, 90], axis=1)
        t50_cov80 = float(np.mean((t50_true >= q10) & (t50_true <= q90)))

        # Major merger AUROC 0-2 Gyr
        vm2 = vm_t[:, 4]
        tf = extract_window_event(nm_t[vm2], lmu_t[vm2], fgp_t[vm2], 1, 4, 0.25, 1.0).astype(int)
        sf = extract_window_event(res["n_mergers"][vm2], res["merger_log_mu"][vm2], res["merger_fgas_pair"][vm2], 1, 4, 0.25, 1.0)
        auroc_maj = float(roc_auc_score(tf, np.mean(sf, axis=1)))

        sum_rows.append(
            {
                "scenario": name,
                "dlog_mstar_cov80": float(np.mean(cov80_m)),
                "dlog_mstar_skill_peak": float(np.max(skill_m)),
                "dlog_mstar_skill_mean": float(np.mean(skill_m)),
                "t50_crps": t50_crps,
                "t50_cov80": t50_cov80,
                "major_auroc_0_2gyr": auroc_maj,
            }
        )

    df_sum = pd.DataFrame(sum_rows)
    df_curv = pd.DataFrame(curve_rows)
    df_sum.to_csv(RESULTS_DIR / "ext5_noise_propagation_summary.csv", index=False)
    df_curv.to_csv(RESULTS_DIR / "ext5_noise_propagation_curves.csv", index=False)
    print(df_sum.to_string(index=False))
    return df_curv


def run_part_b_real_sdss_manga(device: torch.device) -> pd.DataFrame:
    print("\n=== Part B: Real SDSS DR10 & SDSS-IV MaNGA Galaxy Posterior Inference ===", flush=True)
    sdss = pd.read_parquet(DERIVED_DIR / "sdss_nearby_256" / "sdss_nearby_clean.parquet")
    manga = pd.read_parquet(DERIVED_DIR / "manga_latent_256" / "manga_256_ok.parquet")

    sdss_sub = sdss[["z", "log_mstar", "log_ssfr", "re_arcsec"]].copy()
    sdss_sub["survey"] = "SDSS-DR10"
    manga_sub = manga[["z", "log_mstar", "log_ssfr", "re_arcsec"]].copy()
    manga_sub["survey"] = "SDSS-IV MaNGA"

    real_df = pd.concat([sdss_sub, manga_sub], ignore_index=True)
    real_df = real_df[
        (real_df["z"] > 0.003)
        & (real_df["z"] < 0.25)
        & (real_df["log_mstar"] >= 9.5)
        & (real_df["log_mstar"] <= 12.2)
        & (real_df["re_arcsec"] > 0.5)
        & np.isfinite(real_df["log_ssfr"])
    ].copy()
    real_df["log_ssfr"] = real_df["log_ssfr"].clip(-13.0, -7.5)
    real_df["re_kpc"] = [r * kpc_per_arcsec(float(z)) for r, z in zip(real_df["re_arcsec"], real_df["z"])]
    real_df = real_df[(real_df["re_kpc"] >= 0.3) & (real_df["re_kpc"] <= 50.0)].copy()
    real_df["log_re_kpc"] = np.log10(real_df["re_kpc"])
    real_df["z_obs"] = real_df["z"].astype(np.float32)
    real_df["age_obs_gyr"] = [cosmic_age_gyr(float(z)) for z in real_df["z_obs"]]

    # Stratified subsample of 1,500 real galaxies across M* and sSFR
    rng = np.random.default_rng(42)
    if len(real_df) > 1500:
        idx = rng.choice(len(real_df), size=1500, replace=False)
        real_df = real_df.iloc[np.sort(idx)].reset_index(drop=True)
    print(f"Selected {len(real_df):,} real galaxies ({real_df['survey'].value_counts().to_dict()})", flush=True)

    # Use L1_plus_Re (z_obs, log_mstar, log_ssfr, log_re_kpc) with MC observational error propagation
    model, ckpt = load_model("L1_plus_Re", device)
    obs_cols = ckpt["obs_cols"]
    obs_raw = real_df[obs_cols].to_numpy(dtype=np.float32)
    sig_real = np.array([0.0005, 0.10, 0.20, 0.05], dtype=np.float32)
    t_grid = np.arange(0.0, 7.01, 0.5, dtype=np.float32)

    res = sample_mc_noisy(
        model, ckpt, obs_raw, real_df["z_obs"].to_numpy(dtype=np.float32),
        real_df["age_obs_gyr"].to_numpy(dtype=np.float32), t_grid, sig_real,
        mc_draws=16, trees_per_draw=4, device=device, seed=2026,
    )

    vm_all = np.ones((len(real_df), len(t_grid)), dtype=bool)
    t50_s = compute_t50(res["mpb_features"][:, :, :, 0], t_grid, vm_all[:, None, :])
    real_df["pred_t50_med"] = np.median(t50_s, axis=1)
    real_df["pred_t50_iqr"] = np.percentile(t50_s, 75, axis=1) - np.percentile(t50_s, 25, axis=1)

    maj_3g = extract_window_event(res["n_mergers"], res["merger_log_mu"], res["merger_fgas_pair"], 1, 6, 0.25, 1.0, "all")
    any_3g = extract_window_event(res["n_mergers"], res["merger_log_mu"], res["merger_fgas_pair"], 1, 6, 0.10, 1.0, "all")
    wet_3g = extract_window_event(res["n_mergers"], res["merger_log_mu"], res["merger_fgas_pair"], 1, 6, 0.10, 1.0, "wet")
    real_df["p_major_3gyr"] = np.mean(maj_3g, axis=1)
    real_df["p_wet_given_merger"] = (wet_3g.sum(axis=1) + 0.5) / (any_3g.sum(axis=1) + 1.0)

    # Classify real galaxies into SFMS, Green Valley, Quiescent
    def classify_pop(ssfr: float) -> str:
        if ssfr >= -10.5:
            return "Star-Forming"
        if ssfr >= -11.5:
            return "Green Valley"
        return "Quiescent"

    real_df["population"] = [classify_pop(x) for x in real_df["log_ssfr"]]
    real_df.to_parquet(RESULTS_DIR / "ext5_real_sdss_manga_posteriors.parquet", index=False)

    pop_summary = real_df.groupby("population")[["pred_t50_med", "pred_t50_iqr", "p_major_3gyr", "p_wet_given_merger"]].mean()
    pop_summary["count"] = real_df.groupby("population").size()
    pop_summary.to_csv(RESULTS_DIR / "ext5_real_sdss_manga_summary.csv")
    print("\n--- Real SDSS/MaNGA Inferred Merger-History Demographics ---")
    print(pop_summary.to_string())
    return real_df


def make_fig_ext5(df_curv: pd.DataFrame, real_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # (a) Noise propagation impact on CRPS Skill horizon
    ax = axes[0]
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0)
    styles = [
        ("Noise-Free (Ideal)", "#222222", "-", "o"),
        ("SDSS/DESI (Naive)", "#1f77b4", "--", "s"),
        ("SDSS/DESI (MC Prop.)", "#1f77b4", "-", "s"),
        ("JWST (Naive)", "#d95f02", "--", "^"),
        ("JWST (MC Prop.)", "#d95f02", "-", "^"),
    ]
    df_sum = pd.read_csv(RESULTS_DIR / "ext5_noise_propagation_summary.csv").set_index("scenario")
    for sc, col, ls, mk in styles:
        d = df_curv[df_curv["scenario"] == sc].sort_values("t_lb_gyr")
        cov = float(df_sum.loc[sc, "dlog_mstar_cov80"]) * 100.0
        ax.plot(d["t_lb_gyr"], d["crps_skill"], color=col, ls=ls, marker=mk, ms=4.2, lw=1.8, label=f"{sc} (cov {cov:.0f}%)")
    ax.set_xlabel(r"Lookback time $t_{\mathrm{lb}}$ [Gyr]")
    ax.set_ylabel(r"$\Delta\log M_*$ CRPS Skill (L2)")
    ax.set_ylim(-0.44, 0.52)
    ax.set_title("(a) Survey Noise Impact & MC Calibration", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    # (b) Real SDSS/MaNGA M* - sSFR plane colored by inferred t50
    ax = axes[1]
    sc1 = ax.scatter(
        real_df["log_mstar"], real_df["log_ssfr"],
        c=real_df["pred_t50_med"], cmap="plasma", s=12, alpha=0.82, vmin=4.0, vmax=7.0, edgecolors="none",
    )
    ax.axhline(-10.5, color="#444444", ls="--", lw=0.8, alpha=0.7)
    ax.axhline(-11.5, color="#444444", ls="--", lw=0.8, alpha=0.7)
    ax.set_xlabel(r"Observed $\log_{10}(M_*/M_\odot)$ (SDSS + MaNGA)")
    ax.set_ylabel(r"Observed $\log_{10}(\mathrm{sSFR}/\mathrm{yr}^{-1})$")
    ax.set_title(r"(b) Real Galaxies: Inferred $t_{50}$ [Gyr]", loc="left")
    ax.grid(alpha=0.2, lw=0.5)
    cb1 = plt.colorbar(sc1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label(r"Median $t_{50}$ [Gyr]")

    # (c) Real SDSS/MaNGA M* - sSFR plane colored by P(Wet | Merger)
    ax = axes[2]
    sc2 = ax.scatter(
        real_df["log_mstar"], real_df["log_ssfr"],
        c=real_df["p_wet_given_merger"], cmap="coolwarm_r", s=12, alpha=0.82, vmin=0.05, vmax=0.65, edgecolors="none",
    )
    ax.axhline(-10.5, color="#444444", ls="--", lw=0.8, alpha=0.7)
    ax.axhline(-11.5, color="#444444", ls="--", lw=0.8, alpha=0.7)
    ax.set_xlabel(r"Observed $\log_{10}(M_*/M_\odot)$ (SDSS + MaNGA)")
    ax.set_ylabel(r"Observed $\log_{10}(\mathrm{sSFR}/\mathrm{yr}^{-1})$")
    ax.set_title(r"(c) Real Galaxies: $P(\mathrm{wet} \mid \mathrm{merger})$", loc="left")
    ax.grid(alpha=0.2, lw=0.5)
    cb2 = plt.colorbar(sc2, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label(r"$P(\mathrm{wet} \mid \mathrm{merger})$")

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_ext5_real_survey_application.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_ext5_real_survey_application.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ext5_real_survey_application.pdf/.png")


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    df_curv = run_part_a_noise_propagation(device)
    real_df = run_part_b_real_sdss_manga(device)
    make_fig_ext5(df_curv, real_df)


if __name__ == "__main__":
    main()
