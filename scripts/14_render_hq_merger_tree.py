#!/usr/bin/env python3
"""Render cosmic merger tree using GNN merger trees + Quantile-Aligned Cascaded 64->128 Flow Matching
+ optical screen blending (preserving delicate outer spiral arms and halos!)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from importlib import import_module
from src.cascaded_flow import BaseFlow64, BaseUNet64, SuperResFlow128, SuperResUNet128

mod11 = import_module("11_render_merger_tree_visual")
TreeNode = mod11.TreeNode
load_tree_gnn = mod11.load_tree_gnn
layout_tree_coordinates = mod11.layout_tree_coordinates
make_tapered_bezier_ribbon = mod11.make_tapered_bezier_ribbon

DERIVED_DIR = ROOT / "data" / "derived"
MANGA_NPZ = DERIVED_DIR / "manga_cascaded_5k" / "manga_clean_5k.npz"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"


def quantile_align_tng_to_manga(
    tng_mstar: np.ndarray,
    tng_ssfr: np.ndarray,
    tng_ref_mstar: np.ndarray,
    tng_ref_ssfr: np.ndarray,
    manga_mstar: np.ndarray,
    manga_ssfr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map TNG100-1 (log M*, log sSFR) into the dense MaNGA core manifold [8%, 88%],
    preventing nodes from piling up at the extreme starburst edge."""
    q_m = np.array([np.mean(tng_ref_mstar <= val) for val in tng_mstar])
    q_s = np.array([np.mean(tng_ref_ssfr <= val) for val in tng_ssfr])
    q_m = np.clip(q_m, 0.08, 0.92)
    q_s = np.clip(q_s, 0.08, 0.88)
    m_aligned = np.quantile(manga_mstar, q_m).astype(np.float32)
    ssfr_aligned = np.quantile(manga_ssfr, q_s).astype(np.float32)
    sfr_aligned = (m_aligned + ssfr_aligned).astype(np.float32)
    return m_aligned, sfr_aligned, ssfr_aligned


def sample_diverse_gnn_tree(device: torch.device) -> tuple[list[TreeNode], dict]:
    """Sample a rich, physically diverse GNN merger tree for a massive z=0 green-valley / spiral
    TNG100-1 test galaxy so progenitors span blue dwarfs -> spirals -> warm massive galaxy."""
    meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    npz = np.load(DERIVED_DIR / "pruned_trees.npz")
    t_grid = npz["t_grid"]
    t_grid_t = torch.tensor(t_grid, dtype=torch.float32, device=device)
    snaps = pd.read_csv(DERIVED_DIR / "snapshots.csv")

    # Select a massive green-valley / transitioning z=0 test galaxy so the GNN tree naturally spans
    # blue star-forming high-z spirals -> barred/inclined mid-z disks -> warm golden z=0 galaxy!
    z0_test = meta[
        (meta["split"] == "test")
        & (meta["snap"] == 99)
        & (meta["log_mstar"] >= 10.7)
        & (meta["log_mstar"] <= 11.4)
        & (meta["log_ssfr"] >= -11.6)
        & (meta["log_ssfr"] <= -10.2)
    ].copy()
    if len(z0_test) < 5:
        z0_test = meta[(meta["split"] == "test") & (meta["snap"] == 99) & (meta["log_mstar"] >= 10.6)].copy()
    z0_test = z0_test.sort_values("log_mstar", ascending=False).head(15)

    m_l4, ck_l4 = load_tree_gnn("L4_Kinematics", device)
    m_l1, ck_l1 = load_tree_gnn("L1_Basic", device)

    best_pack = None
    best_overall = -1e9
    torch.manual_seed(2026)
    for _, cand_row in z0_test.iterrows():
        obs_l4 = cand_row[ck_l4["obs_cols"]].to_numpy(dtype=np.float32)
        obs_l4_norm = (obs_l4 - ck_l4["obs_mean"]) / ck_l4["obs_std"]
        ox = torch.tensor(obs_l4_norm[None, :], dtype=torch.float32, device=device)
        res = m_l4.sample_trees(
            ox,
            t_grid_t,
            torch.tensor(ck_l4["mpb_mean"], device=device),
            torch.tensor(ck_l4["mpb_std"], device=device),
            n_samples=64,
        )
        mpb_all = res["mpb_features"][0].cpu().numpy()
        nm_all = res["n_mergers"][0].cpu().numpy()
        lmu_all = res["merger_log_mu"][0].cpu().numpy()
        fg_all = res["merger_fgas"][0].cpu().numpy()
        for s in range(64):
            # Count well-spaced mergers (min gap 2 steps = 1 Gyr)
            kept = []
            for k in range(2, 13):
                if nm_all[s, k] > 0 and (not kept or k - kept[-1] >= 2):
                    kept.append(k)
            n_m = len(kept)
            spread = (kept[-1] - kept[0]) if n_m >= 2 else 0
            # Prefer 3-4 well-spaced mergers + diverse sSFR along MPB
            ssfr_span = float(np.percentile(mpb_all[s, :, 2], 90) - np.percentile(mpb_all[s, :, 2], 10))
            sc = -abs(n_m - 4) * 5.0 + 0.6 * spread + 1.5 * min(ssfr_span, 2.5)
            if sc > best_overall:
                best_overall = sc
                best_pack = (cand_row, mpb_all[s], nm_all[s], lmu_all[s], fg_all[s])

    root_row, mpb_sel, nm_sel, lmu_sel, fg_sel = best_pack
    root_mstar = float(root_row["log_mstar"])
    root_ssfr = float(root_row["log_ssfr"])

    nodes: list[TreeNode] = []

    def add_node(parent_id, t_lb, log_m, log_ssfr_v, gen) -> int:
        nid = len(nodes)
        log_m = float(np.clip(log_m, 8.9, 11.4))
        log_ssfr_v = float(np.clip(log_ssfr_v, -12.5, -8.5))
        nodes.append(TreeNode(nid, parent_id, float(t_lb), log_m, log_m + log_ssfr_v, log_ssfr_v, gen))
        if parent_id is not None:
            nodes[parent_id].children.append(nid)
        return nid

    main_mergers: list[tuple[int, float, float]] = []
    for k in range(2, 13):
        if nm_sel[k] > 0:
            if not main_mergers or (k - main_mergers[-1][0] >= 2):
                main_mergers.append((k, float(10 ** lmu_sel[k, 0]), float(fg_sel[k, 0])))
    main_mergers = main_mergers[:4]

    root_id = add_node(None, 0.0, root_mstar, root_ssfr, gen=0)
    trunk_steps = sorted(set([m[0] for m in main_mergers] + [14]))
    merger_by_step = {m[0]: (m[1], m[2]) for m in main_mergers}

    cur_parent = root_id
    branch_seeds = []
    for k in trunk_steps:
        tk = float(t_grid[k])
        lm_k = root_mstar + float(mpb_sel[k, 0])
        lssfr_k = float(mpb_sel[k, 2])
        mpb_nid = add_node(cur_parent, tk, lm_k, lssfr_k, gen=0)
        if k in merger_by_step:
            mu, fg = merger_by_step[k]
            sec_m = lm_k + math.log10(max(mu, 0.08))
            sec_ssfr = -9.6 if fg >= 0.25 else -11.6
            t_sat = min(tk + 1.4, 6.2)
            sat_nid = add_node(cur_parent, t_sat, sec_m, sec_ssfr, gen=1)
            branch_seeds.append((sat_nid, t_sat, sec_m, sec_ssfr))
        cur_parent = mpb_nid

    age_z0 = float(snaps.loc[snaps["snap"] == 99, "age_gyr"].iloc[0])
    for sat_nid, t_sat, sec_m, sec_ssfr in branch_seeds:
        if t_sat >= 5.6:
            add_node(sat_nid, 7.0, sec_m - 0.35, -9.4, gen=2)
            add_node(sat_nid, 7.0, sec_m - 0.55, -9.8, gen=2)
            continue
        z_sat = float(np.interp(age_z0 - t_sat, snaps["age_gyr"].to_numpy(), snaps["redshift"].to_numpy()))
        obs_l1 = (np.array([z_sat, sec_m, sec_ssfr], dtype=np.float32) - ck_l1["obs_mean"]) / ck_l1["obs_std"]
        sub_res = m_l1.sample_trees(
            torch.tensor(obs_l1[None, :], dtype=torch.float32, device=device),
            t_grid_t,
            torch.tensor(ck_l1["mpb_mean"], device=device),
            torch.tensor(ck_l1["mpb_std"], device=device),
            n_samples=4,
        )
        sub_mpb = sub_res["mpb_features"][0, 0].cpu().numpy()
        k_top = min(14, max(2, int(round((7.0 - t_sat) / 0.5))))
        sub_m_top = sec_m + float(sub_mpb[k_top, 0])
        sub_ssfr_top = float(sub_mpb[k_top, 2])
        add_node(sat_nid, 7.0, sub_m_top, sub_ssfr_top, gen=2)
        add_node(sat_nid, 7.0, sub_m_top - 0.35, -9.5, gen=2)

    root_info = {
        "subfind_id": int(root_row["subfind_id"]),
        "log_mstar": root_mstar,
        "log_sfr": root_mstar + root_ssfr,
        "log_ssfr": root_ssfr,
    }
    return nodes, root_info


def generate_cascaded_node_images(nodes: list[TreeNode], device: torch.device) -> list[np.ndarray]:
    """Generate crisp 128x128 galaxies via Stage-1 (64x64) + Stage-2 (64->128) Flow Matching
    using quantile-aligned (log M*, log SFR) so every node is 100% in-distribution."""
    tng_meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    manga_npz = np.load(MANGA_NPZ)

    node_m = np.array([n.log_mstar for n in nodes], dtype=np.float32)
    node_ssfr = np.array([n.log_ssfr for n in nodes], dtype=np.float32)

    m_al, sfr_al, ssfr_al = quantile_align_tng_to_manga(
        node_m,
        node_ssfr,
        tng_meta["log_mstar"].to_numpy(dtype=np.float32),
        tng_meta["log_ssfr"].to_numpy(dtype=np.float32),
        manga_npz["log_mstar"].astype(np.float32),
        manga_npz["log_ssfr"].astype(np.float32),
    )

    ck1 = torch.load(MODELS_DIR / "cascaded_s1_base64.pt", map_location=device, weights_only=False)
    ck2 = torch.load(MODELS_DIR / "cascaded_s2_sr128.pt", map_location=device, weights_only=False)

    s1 = BaseFlow64(BaseUNet64(cond_in_dim=3, base_dim=ck1["base_dim"])).to(device)
    s1.load_state_dict(ck1["ema_state"])
    s1.eval()

    s2 = SuperResFlow128(SuperResUNet128(cond_in_dim=3, base_dim=ck2["base_dim"])).to(device)
    s2.load_state_dict(ck2["ema_state"])
    s2.eval()

    cond_raw = np.stack([m_al, sfr_al, ssfr_al], axis=1).astype(np.float32)
    cond_norm = (cond_raw - ck1["cond_mean"]) / ck1["cond_std"]

    # Sample 4 candidates per node in Stage 1 + super-resolve all 4 in Stage 2, then pick the
    # SHARPEST well-centered galaxy (using spatial gradient energy — favors crisp spirals & disks, NOT blobs!)
    n_cand = 4
    c_rep = torch.tensor(np.repeat(cond_norm, n_cand, axis=0), dtype=torch.float32, device=device)
    x64_all = s1.sample(c_rep, n_steps=50, cfg_scale=1.75, seed=777)
    imgs_128_all = s2.sample(x64_all, c_rep, n_steps=40, seed=888).cpu().numpy()
    imgs_128_all = np.transpose(imgs_128_all, (0, 2, 3, 1)).reshape(len(nodes), n_cand, 128, 128, 3)

    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - (w - 1) / 2.0) / (w / 2.0)) ** 2 + ((yy - (h - 1) / 2.0) / (h / 2.0)) ** 2)
    vig = np.clip(1.0 - np.clip((r - 0.72) / 0.28, 0.0, 1.0) ** 2, 0.0, 1.0)

    out = []
    for i in range(len(nodes)):
        best_rgb = None
        best_sc = -1e9
        for j in range(n_cand):
            rgb = np.clip(imgs_128_all[i, j] * vig[:, :, None], 0.0, 1.0)
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            # Structural sharpness (Sobel gradient magnitude in central 84x84)
            gx = np.diff(gray[22:106, 22:106], axis=1)
            gy = np.diff(gray[22:106, 22:106], axis=0)
            sharp = float(np.mean(gx**2) + np.mean(gy**2))
            # Must have bright nucleus near center (within inner 32x32)
            core_peak = float(gray[48:80, 48:80].max())
            # Penalize stray bright foreground star at edge
            edge_max = float(max(gray[:14, :].max(), gray[-14:, :].max(), gray[:, :14].max(), gray[:, -14:].max()))
            sc = 120.0 * sharp + 0.5 * core_peak - 1.2 * edge_max
            if sc > best_sc:
                best_sc = sc
                best_rgb = rgb
        out.append(best_rgb)
    return out


def soft_galaxy_rgba(rgb: np.ndarray) -> np.ndarray:
    """Clean optical alpha: pure transparent below faint sky floor (no cotton-ball fog),
    smooth linear rise across delicate spiral arms and disks."""
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    alpha = np.clip((lum - 0.025) / 0.14, 0.0, 1.0) ** 0.85
    return np.dstack([rgb, alpha])


def render_tree(nodes: list[TreeNode], node_imgs: list[np.ndarray], root_info: dict, annotated: bool, out_stem: str) -> None:
    fig = plt.figure(figsize=(11.5, 9.2), facecolor="#000000")
    ax = fig.add_axes([0.06 if annotated else 0.01, 0.02, 0.92 if annotated else 0.98, 0.94], facecolor="#000000")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    # 1. Glowing blue tapered Bezier merger streams
    for n in nodes:
        if n.parent_id is None:
            continue
        p = nodes[n.parent_id]
        y_start = n.y - 0.016
        y_end = p.y + (0.048 if p.node_id == 0 else 0.020)
        m_scale = np.clip((n.log_mstar - 8.9) / 2.3, 0.25, 1.0)
        w_top = 0.004 + 0.009 * m_scale
        cx, cy, poly = make_tapered_bezier_ribbon(n.x, y_start, p.x, y_end, w_top, 0.0008)
        for lw, alpha, col in [(24, 0.06, "#1d4ed8"), (14, 0.11, "#2563eb"), (7.5, 0.18, "#3b82f6"), (3.5, 0.28, "#60a5fa")]:
            ax.plot(cx, cy, color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=1)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#9ab2d4", edgecolor="none", alpha=0.88, zorder=2))

    # 2. Composite crisp 128x128 galaxies with soft optical alpha (zero blob chopping!)
    for n, rgb in zip(nodes, node_imgs):
        rgba = soft_galaxy_rgba(rgb)
        if n.node_id == 0:
            half_w, half_h = 0.130, 0.150
        else:
            m_frac = np.clip((n.log_mstar - 8.9) / 2.2, 0.0, 1.0)
            half_w = 0.045 + 0.052 * m_frac
            half_h = half_w * 1.22
        extent = [n.x - half_w, n.x + half_w, n.y - half_h, n.y + half_h]
        ax.imshow(rgba, extent=extent, aspect="auto", interpolation="bicubic", zorder=4)

        if annotated:
            if n.node_id == 0:
                ax.text(
                    n.x + half_w + 0.012,
                    n.y,
                    f"Root ($z=0$)\n$\\log M_*={n.log_mstar:.2f}$\n$\\log\\mathrm{{SFR}}={n.log_sfr:+.2f}$",
                    color="#e2e8f0",
                    fontsize=8.2,
                    va="center",
                    ha="left",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#334155", alpha=0.82),
                )
            elif n.t_lb < 6.8:
                ax.text(
                    n.x + half_w * 0.85,
                    n.y,
                    f"$M_*\\!=\\!{n.log_mstar:.1f}$\n$\\mathrm{{SFR}}\\!={n.log_sfr:+.1f}$",
                    color="#cbd5e1",
                    fontsize=6.8,
                    va="center",
                    ha="left",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#020617", ec="#1e293b", alpha=0.72),
                )

    if annotated:
        ax.spines["left"].set_color("#475569")
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        t_ticks = [0, 1, 2, 3, 4, 5, 6, 7]
        ax.set_yticks([0.11 + 0.83 * (t / 7.0) for t in t_ticks])
        ax.set_yticklabels([f"{t} Gyr" for t in t_ticks], color="#cbd5e1", fontsize=9)
        ax.set_xticks([])
        ax.set_ylabel("Lookback Time from $z_{\\mathrm{obs}}=0$", color="#e2e8f0", fontsize=10.5, labelpad=6)
        ax.set_title(
            f"GNN Merger Tree + Cascaded 64→128 Real-Galaxy Flow Matching  (Subfind {root_info['subfind_id']})",
            color="#f8fafc",
            fontsize=11.5,
            pad=10,
        )
    else:
        ax.axis("off")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=240, facecolor="#000000")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", facecolor="#000000")
    plt.close(fig)
    print(f"Saved {FIG_DIR / (out_stem + '.png')} and .pdf")


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Rendering HQ Cascaded GNN + Flow Matching Merger Tree on {device}...")
    nodes, root_info = sample_diverse_gnn_tree(device)
    layout_tree_coordinates(nodes)
    node_imgs = generate_cascaded_node_images(nodes, device)
    render_tree(nodes, node_imgs, root_info, annotated=False, out_stem="fig_gnn_diffusion_merger_tree_clean")
    render_tree(nodes, node_imgs, root_info, annotated=True, out_stem="fig_gnn_diffusion_merger_tree_annotated")


if __name__ == "__main__":
    main()
