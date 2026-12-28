#!/usr/bin/env python3
"""Render Hybrid Optical + JWST NIRCam 256x256 Cosmic Merger Tree using Conditional Tree-GNN
+ GalaxyFlow256 Multi-Band Model:
  - Upper high-redshift half (z >= 0.35): JWST NIRCam Short-Wave (F115W, F150W, F277W)
  - Lower low-redshift half  (z <  0.35): Optical SDSS DR17 + Legacy DR10 (g, r, z)
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL
from matplotlib.patches import Polygon
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.latent_flow_256 import LatentFlowMatching256, LatentUNet32, VAE_SCALE

mod11 = import_module("11_render_merger_tree_visual")
mod14 = import_module("14_render_hq_merger_tree")
mod18 = import_module("18_render_256_merger_tree")

TreeNode = mod11.TreeNode
layout_tree_coordinates = mod11.layout_tree_coordinates
make_tapered_bezier_ribbon = mod11.make_tapered_bezier_ribbon
sample_diverse_gnn_tree = mod14.sample_diverse_gnn_tree
quantile_align_tng_to_manga = mod14.quantile_align_tng_to_manga
lookback_to_redshift_and_age = mod18.lookback_to_redshift_and_age
boost_cosmic_vibrance = mod18.boost_cosmic_vibrance
soft_rgba_256 = mod18.soft_rgba_256
draw_cosmic_backdrop = mod18.draw_cosmic_backdrop
draw_left_cosmic_timeline = mod18.draw_left_cosmic_timeline

DERIVED_DIR = ROOT / "data" / "derived"
NEARBY_OK = DERIVED_DIR / "sdss_nearby_256" / "sdss_nearby_clean.parquet"
JWST_OK = Path("/Users/daiki/Desktop/研究/GalaxyFlow256/data/derived/jwst_ceers_256/jwst_ceers_ok.parquet")
MULTIBAND_CKPT = Path("/Users/daiki/Desktop/研究/GalaxyFlow256/results/models/galaxy_flow_256_multiband.pt")
FIG_DIR = ROOT / "figures"

Z_JWST_SPLIT = 0.35  # Nodes with z >= 0.35 rendered in JWST NIRCam SW; z < 0.35 in Optical DR10


@torch.no_grad()
def generate_hybrid_node_images(nodes: list[TreeNode], device: torch.device) -> tuple[list[np.ndarray], list[bool]]:
    tng_meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    opt_df = pd.read_parquet(NEARBY_OK)
    jwst_df = pd.read_parquet(JWST_OK)

    node_m = np.array([n.log_mstar for n in nodes], dtype=np.float32)
    node_ssfr = np.array([n.log_ssfr for n in nodes], dtype=np.float32)

    # Quantile-align separately to Optical (low-z) and JWST CEERS (high-z)
    m_opt, sfr_opt, ssfr_opt = quantile_align_tng_to_manga(
        node_m, node_ssfr,
        tng_meta["log_mstar"].to_numpy(dtype=np.float32),
        tng_meta["log_ssfr"].to_numpy(dtype=np.float32),
        opt_df["log_mstar"].to_numpy(dtype=np.float32),
        opt_df["log_ssfr"].to_numpy(dtype=np.float32),
    )
    m_jw, sfr_jw, ssfr_jw = quantile_align_tng_to_manga(
        node_m, node_ssfr,
        tng_meta["log_mstar"].to_numpy(dtype=np.float32),
        tng_meta["log_ssfr"].to_numpy(dtype=np.float32),
        jwst_df["log_mstar"].to_numpy(dtype=np.float32),
        jwst_df["log_ssfr"].to_numpy(dtype=np.float32),
    )

    rng = np.random.default_rng(2029)
    cond8_list = []
    is_jwst_list = []
    for i, n in enumerate(nodes):
        zn, _ = lookback_to_redshift_and_age(n.t_lb)
        use_jwst = zn >= Z_JWST_SPLIT
        is_jwst_list.append(use_jwst)
        if n.node_id == 0:
            ba = 0.86
        elif i in (4, 11):
            ba = float(rng.uniform(0.55, 0.65))
        else:
            ba = float(rng.uniform(0.74, 0.90))

        if use_jwst:
            # Condition on JWST NIRCam SW (F115W/150W/277W) at the node's true redshift z
            cond8_list.append([m_jw[i], sfr_jw[i], ssfr_jw[i], ba, zn, 0.0, 1.0, 0.0])
        else:
            # Condition on Optical SDSS+DR10 (g, r, z)
            cond8_list.append([m_opt[i], sfr_opt[i], ssfr_opt[i], ba, 0.024, 1.0, 0.0, 0.0])

    ck = torch.load(MULTIBAND_CKPT, map_location=device, weights_only=False)
    model = LatentFlowMatching256(LatentUNet32(latent_ch=4, cond_in_dim=8, base_dim=int(ck["base_dim"]))).to(device)
    model.load_state_dict(ck["ema_state"])
    model.eval()
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()

    cond_raw = np.array(cond8_list, dtype=np.float32)
    cond_norm = (cond_raw - ck["cond_mean"]) / ck["cond_std"]

    n_cand = 12
    c_rep = torch.tensor(np.repeat(cond_norm, n_cand, axis=0), dtype=torch.float32, device=device)
    z_all = model.sample_latents(c_rep, n_steps=50, cfg_scale=2.45, seed=2029)

    decoded = []
    for i in range(0, len(z_all), 8):
        x = vae.decode(z_all[i : i + 8] / VAE_SCALE).sample
        x = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()
        decoded.append(np.transpose(x, (0, 2, 3, 1)))
    imgs_all = np.concatenate(decoded, axis=0).reshape(len(nodes), n_cand, 256, 256, 3)

    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - (w - 1) / 2.0) / (w / 2.0)) ** 2 + ((yy - (h - 1) / 2.0) / (h / 2.0)) ** 2)
    vig = np.clip(1.0 - np.clip((r - 0.76) / 0.24, 0.0, 1.0) ** 2, 0.0, 1.0)

    out = []
    for i in range(len(nodes)):
        best_rgb = None
        best_sc = -1e9
        for j in range(n_cand):
            rgb = np.clip(imgs_all[i, j] * vig[:, :, None], 0.0, 1.0)
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            br = gray > 0.14
            if int(br.sum()) > 100:
                rm, gm, bm = float(rgb[:, :, 0][br].mean()), float(rgb[:, :, 1][br].mean()), float(rgb[:, :, 2][br].mean())
                if rm > 1.16 * gm and bm > 1.16 * gm:
                    continue
            gx = np.diff(gray[36:220, 36:220], axis=1)
            gy = np.diff(gray[36:220, 36:220], axis=0)
            sharp = float(np.mean(gx**2) + np.mean(gy**2))
            core_peak = float(gray[96:160, 96:160].max())
            outer_ring = float(gray[(r > 0.78) & (r < 0.96)].mean())
            arm_contrast = float(np.percentile(gray[44:212, 44:212], 92) - np.percentile(gray[44:212, 44:212], 35))
            # For JWST nodes, gently penalize high-frequency outer speckle noise so only crisp spirals/disks win
            outer_var = float(np.std(gray[r > 0.72]))
            sc = 260.0 * sharp + 0.42 * core_peak + 0.35 * arm_contrast - 1.7 * outer_ring - (1.8 * outer_var if is_jwst_list[i] else 0.0)
            if sc > best_sc:
                best_sc = sc
                best_rgb = rgb
        if best_rgb is None:
            best_rgb = np.clip(imgs_all[i, 0] * vig[:, :, None], 0.0, 1.0)
        out.append(boost_cosmic_vibrance(best_rgb, sat=1.15, sharp_amt=0.26))
    return out, is_jwst_list


def render_hybrid_tree(nodes: list[TreeNode], node_imgs: list[np.ndarray], is_jwst: list[bool], root_info: dict, annotated: bool, out_stem: str) -> None:
    fig_w, fig_h = 13.4, 9.8
    ax_rect = [0.145, 0.03, 0.840, 0.905 if annotated else 0.935]
    ax_aspect = (fig_w * ax_rect[2]) / (fig_h * ax_rect[3])

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#02040a")
    ax = fig.add_axes(ax_rect, facecolor="#02040a")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    root_node = nodes[0]
    draw_cosmic_backdrop(ax, root_node.x, root_node.y)
    draw_left_cosmic_timeline(fig, ax, annotated=annotated)

    # Subtle horizontal survey-transition divider at z = 0.35 (t_lb = 4.0 Gyr)
    y_split = 0.11 + 0.83 * (4.0 / 7.0)
    ax.axhline(y_split, color="#fbbf24", lw=0.85, ls=(0, (6, 6)), alpha=0.35, zorder=1.0)
    ax.text(
        0.015, y_split + 0.012, "▲  JWST NIRCam (F115W / F150W / F277W)  [z ≥ 0.35]",
        color="#fbbf24", fontsize=7.6, fontweight="bold", ha="left", va="bottom", alpha=0.92, zorder=6,
        bbox=dict(boxstyle="round,pad=0.20", fc="#02040a", ec="none", alpha=0.78),
    )
    ax.text(
        0.015, y_split - 0.014, "▼  Optical SDSS DR17 + Legacy DR10 (g / r / z)  [z < 0.35]",
        color="#38bdf8", fontsize=7.6, fontweight="bold", ha="left", va="top", alpha=0.92, zorder=6,
        bbox=dict(boxstyle="round,pad=0.20", fc="#02040a", ec="none", alpha=0.78),
    )

    # 1. Luminous electric-blue tapered Bezier merger streams
    for n in nodes:
        if n.parent_id is None:
            continue
        p = nodes[n.parent_id]
        y_start = n.y - 0.015
        y_end = p.y + (0.048 if p.node_id == 0 else 0.018)
        m_scale = np.clip((n.log_mstar - 8.9) / 2.3, 0.25, 1.0)
        w_top = 0.0042 + 0.0092 * m_scale
        cx, cy, poly = make_tapered_bezier_ribbon(n.x, y_start, p.x, y_end, w_top, 0.0007)
        for lw, alpha, col in [
            (32, 0.055, "#0c4a6e"), (20, 0.10, "#1d4ed8"), (11.5, 0.18, "#2563eb"), (6.0, 0.28, "#38bdf8"), (2.4, 0.42, "#bae6fd"),
        ]:
            ax.plot(cx, cy, color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=1.5)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#b8d4f4", edgecolor="none", alpha=0.86, zorder=2.2))
        ax.scatter([p.x], [y_end], s=140 * m_scale, color="#38bdf8", alpha=0.14, edgecolors="none", zorder=2.5)

    # 2. Composite 1:1 256x256 galaxies
    for n, rgb, jw in zip(nodes, node_imgs, is_jwst):
        rgba = soft_rgba_256(rgb)
        if n.node_id == 0:
            half_w = 0.098
        else:
            m_frac = np.clip((n.log_mstar - 8.9) / 2.2, 0.0, 1.0)
            t_scale = 0.72 if n.t_lb >= 6.5 else (0.86 if n.t_lb >= 5.2 else 1.0)
            half_w = (0.030 + 0.038 * m_frac) * t_scale
        half_h = half_w * ax_aspect
        extent = [n.x - half_w, n.x + half_w, n.y - half_h, n.y + half_h]
        ax.imshow(rgba, extent=extent, aspect="auto", interpolation="lanczos", zorder=4)

        if annotated:
            if n.node_id == 0:
                ax.text(
                    n.x + half_w + 0.015, n.y,
                    f"Descendant ($z=0.00$, Optical)\n$\\log M_\\star = {n.log_mstar:.2f}$\n$\\log\\mathrm{{SFR}} = {n.log_sfr:+.2f}$",
                    color="#f1f5f9", fontsize=8.4, va="center", ha="left", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.32", fc="#081226", ec="#38bdf8", lw=0.85, alpha=0.86),
                )
            elif n.t_lb < 6.7:
                zn, _ = lookback_to_redshift_and_age(n.t_lb)
                tag = "JWST" if jw else "Optical"
                ec = "#fbbf24" if jw else "#1e3a5f"
                ax.text(
                    n.x + half_w * 0.88, n.y,
                    f"$z={zn:.2f}$ ({tag})\n$M_\\star\\!=\\!{n.log_mstar:.1f}$  SFR$\\!=\\!{n.log_sfr:+.1f}$",
                    color="#e2e8f0", fontsize=6.8, va="center", ha="left", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#050b18", ec=ec, lw=0.65, alpha=0.78),
                )

    if annotated:
        fig.text(
            0.565, 0.962,
            f"Hybrid JWST + Optical Merger Tree — Tree-GNN × GalaxyFlow256 Multi-Band  (Subfind {root_info['subfind_id']})",
            color="#f8fafc", fontsize=11.4, fontweight="bold", ha="center", va="center",
        )
    else:
        fig.text(
            0.978, 0.018,
            "Conditional Tree-GNN (IllustrisTNG)  ×  GalaxyFlow256 Multi-Band (JWST CEERS + SDSS/Legacy DR10)",
            color="#64748b", fontsize=7.5, ha="right", va="bottom",
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=260, facecolor="#02040a")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", facecolor="#02040a")
    plt.close(fig)
    print(f"Saved {FIG_DIR / (out_stem + '.png')} and .pdf", flush=True)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Rendering Hybrid JWST+Optical 256x256 Cosmic Merger Tree on {device}...", flush=True)
    nodes, root_info = sample_diverse_gnn_tree(device)
    layout_tree_coordinates(nodes)
    node_imgs, is_jwst = generate_hybrid_node_images(nodes, device)
    render_hybrid_tree(nodes, node_imgs, is_jwst, root_info, annotated=False, out_stem="fig_gnn_diffusion_merger_tree_clean")
    render_hybrid_tree(nodes, node_imgs, is_jwst, root_info, annotated=True, out_stem="fig_gnn_diffusion_merger_tree_annotated")


if __name__ == "__main__":
    main()
