#!/usr/bin/env python3
"""Render poster-grade 256x256 Cosmic Merger Tree using Conditional Tree-GNN + 256x256 Latent Flow Matching
(SD-VAE) conditioned on quantile-aligned (log M*, log SFR, log sSFR, axis_ratio b/a)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL
from matplotlib.patches import Polygon
from scipy.ndimage import binary_dilation, gaussian_filter, label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from importlib import import_module
from src.latent_flow_256 import LatentFlowMatching256, LatentUNet32, VAE_SCALE

mod11 = import_module("11_render_merger_tree_visual")
mod14 = import_module("14_render_hq_merger_tree")
TreeNode = mod11.TreeNode
layout_tree_coordinates = mod11.layout_tree_coordinates
make_tapered_bezier_ribbon = mod11.make_tapered_bezier_ribbon
sample_diverse_gnn_tree = mod14.sample_diverse_gnn_tree
quantile_align_tng_to_manga = mod14.quantile_align_tng_to_manga

DERIVED_DIR = ROOT / "data" / "derived"
NEARBY_OK = DERIVED_DIR / "sdss_nearby_256" / "sdss_nearby_clean.parquet"
MANGA_OK = DERIVED_DIR / "manga_crisp_256" / "manga_crisp_256_ok.parquet"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"


@torch.no_grad()
def generate_256_node_images(nodes: list[TreeNode], device: torch.device) -> list[np.ndarray]:
    tng_meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    ckpt_path = MODELS_DIR / "latent_flow_256_nearby.pt"
    if ckpt_path.exists() and NEARBY_OK.exists():
        obs_df = pd.read_parquet(NEARBY_OK)
    else:
        ckpt_path = MODELS_DIR / "latent_flow_256_crisp.pt"
        obs_df = pd.read_parquet(MANGA_OK)

    node_m = np.array([n.log_mstar for n in nodes], dtype=np.float32)
    node_ssfr = np.array([n.log_ssfr for n in nodes], dtype=np.float32)

    m_al, sfr_al, ssfr_al = quantile_align_tng_to_manga(
        node_m,
        node_ssfr,
        tng_meta["log_mstar"].to_numpy(dtype=np.float32),
        tng_meta["log_ssfr"].to_numpy(dtype=np.float32),
        obs_df["log_mstar"].to_numpy(dtype=np.float32),
        obs_df["log_ssfr"].to_numpy(dtype=np.float32),
    )

    # Assign mostly face-on / moderately-inclined axis ratios (b/a = 0.66-0.90) so spiral arms & bars
    # are dramatically visible (never squashed pancakes!), with 1-2 natural tilted spirals (b/a = 0.50-0.58)
    rng = np.random.default_rng(2027)
    ba_vals = []
    for i, n in enumerate(nodes):
        if n.node_id == 0:
            ba_vals.append(0.86)  # Dramatic face-on giant grand-design root galaxy
        elif i in (4, 11):
            ba_vals.append(float(rng.uniform(0.50, 0.58)))  # Natural tilted disk (not squashed!)
        else:
            ba_vals.append(float(rng.uniform(0.68, 0.90)))  # Face-on / moderately inclined spiral
    ba_arr = np.array(ba_vals, dtype=np.float32)

    print(f"Using checkpoint: {ckpt_path.name} (aligned to {len(obs_df):,} real galaxies)")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = LatentFlowMatching256(LatentUNet32(latent_ch=4, cond_in_dim=4, base_dim=ck["base_dim"])).to(device)
    model.load_state_dict(ck["ema_state"])
    model.eval()
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()

    cond_raw = np.stack([m_al, sfr_al, ssfr_al, ba_arr], axis=1).astype(np.float32)
    cond_norm = (cond_raw - ck["cond_mean"]) / ck["cond_std"]

    # Sample 8 candidates per node and select the sharpest, cleanest centered 256x256 galaxy
    n_cand = 8
    c_rep = torch.tensor(np.repeat(cond_norm, n_cand, axis=0), dtype=torch.float32, device=device)
    z_all = model.sample_latents(c_rep, n_steps=50, cfg_scale=2.4, seed=2027)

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
            # Reject rare purple missing-band tint
            br = gray > 0.14
            if int(br.sum()) > 100:
                rm, gm, bm = float(rgb[:, :, 0][br].mean()), float(rgb[:, :, 1][br].mean()), float(rgb[:, :, 2][br].mean())
                if rm > 1.18 * gm and bm > 1.18 * gm:
                    continue
            gx = np.diff(gray[36:220, 36:220], axis=1)
            gy = np.diff(gray[36:220, 36:220], axis=0)
            sharp = float(np.mean(gx**2) + np.mean(gy**2))
            core_peak = float(gray[96:160, 96:160].max())
            outer_ring = float(gray[(r > 0.78) & (r < 0.96)].mean())
            sc = 260.0 * sharp + 0.45 * core_peak - 1.6 * outer_ring
            if sc > best_sc:
                best_sc = sc
                best_rgb = rgb
        if best_rgb is None:
            best_rgb = np.clip(imgs_all[i, 0] * vig[:, :, None], 0.0, 1.0)
        # Subtle natural local-contrast crispness boost (no haloing)
        blur = gaussian_filter(best_rgb, sigma=(1.2, 1.2, 0.0))
        best_rgb = np.clip(best_rgb + 0.24 * (best_rgb - blur), 0.0, 1.0)
        out.append(best_rgb)
    return out


def soft_rgba_256(rgb: np.ndarray) -> np.ndarray:
    """Connected-component central-galaxy alpha mask: 100% eliminates stray background dots & stippling."""
    h, w = rgb.shape[:2]
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - (w - 1) / 2.0) / (w / 2.0)) ** 2 + ((yy - (h - 1) / 2.0) / (h / 2.0)) ** 2)
    rad_mask = np.clip(1.0 - np.clip((r - 0.58) / 0.36, 0.0, 1.0) ** 1.6, 0.0, 1.0)

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lum_s = gaussian_filter(lum, sigma=1.6)

    # Isolate only the central connected galaxy component -> zero stray stars on the blue streams!
    lbl, _ = label(lum_s > 0.042)
    center_lbls = set(np.unique(lbl[cy - 20 : cy + 20, cx - 20 : cx + 20])) - {0}
    if center_lbls:
        keep = binary_dilation(np.isin(lbl, list(center_lbls)), iterations=8)
        cc_mask = np.clip(gaussian_filter(keep.astype(np.float32), sigma=3.5) * 1.15, 0.0, 1.0)
    else:
        cc_mask = np.ones((h, w), dtype=np.float32)

    alpha = np.clip((lum_s - 0.046) / 0.15, 0.0, 1.0) ** 1.0 * rad_mask * cc_mask
    rgb_clean = np.clip((rgb - 0.015) / 0.985, 0.0, 1.0)
    return np.dstack([rgb_clean, alpha])


def render_256_tree(nodes: list[TreeNode], node_imgs: list[np.ndarray], root_info: dict, annotated: bool, out_stem: str) -> None:
    fig_w, fig_h = 12.0, 9.6
    ax_rect = [0.06 if annotated else 0.01, 0.02, 0.92 if annotated else 0.98, 0.94]
    # Exact physical pixel aspect ratio of the axes so every galaxy is rendered 1:1 (ZERO vertical squashing!)
    ax_aspect = (fig_w * ax_rect[2]) / (fig_h * ax_rect[3])

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#000000")
    ax = fig.add_axes(ax_rect, facecolor="#000000")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    # 1. Glowing electric-blue tapered Bezier merger streams
    for n in nodes:
        if n.parent_id is None:
            continue
        p = nodes[n.parent_id]
        y_start = n.y - 0.016
        y_end = p.y + (0.052 if p.node_id == 0 else 0.020)
        m_scale = np.clip((n.log_mstar - 8.9) / 2.3, 0.25, 1.0)
        w_top = 0.004 + 0.009 * m_scale
        cx, cy, poly = make_tapered_bezier_ribbon(n.x, y_start, p.x, y_end, w_top, 0.0008)
        for lw, alpha, col in [(28, 0.08, "#1d4ed8"), (16, 0.14, "#2563eb"), (8.5, 0.22, "#3b82f6"), (4.0, 0.34, "#60a5fa")]:
            ax.plot(cx, cy, color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=1)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#9ab2d4", edgecolor="none", alpha=0.88, zorder=2))

    # 2. Composite razor-sharp 256x256 galaxies at EXACT 1:1 physical aspect ratio!
    # Scale smoothly with stellar mass AND cosmic time (compact crisp progenitors at top -> giant spiral at z=0)
    for n, rgb in zip(nodes, node_imgs):
        rgba = soft_rgba_256(rgb)
        if n.node_id == 0:
            half_w = 0.096
        else:
            m_frac = np.clip((n.log_mstar - 8.9) / 2.2, 0.0, 1.0)
            t_scale = 0.72 if n.t_lb >= 6.5 else (0.86 if n.t_lb >= 5.2 else 1.0)
            half_w = (0.030 + 0.038 * m_frac) * t_scale
        half_h = half_w * ax_aspect  # Exact 1:1 square on screen -> ZERO squashing!
        extent = [n.x - half_w, n.x + half_w, n.y - half_h, n.y + half_h]
        ax.imshow(rgba, extent=extent, aspect="auto", interpolation="lanczos", zorder=4)

        if annotated:
            if n.node_id == 0:
                ax.text(
                    n.x + half_w + 0.012,
                    n.y,
                    f"Root ($z=0$)\n$\\log M_*={n.log_mstar:.2f}$\n$\\log\\mathrm{{SFR}}={n.log_sfr:+.2f}$",
                    color="#e2e8f0",
                    fontsize=8.4,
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
            f"GNN Merger Tree + 256×256 Latent Flow Matching (SD-VAE)  (Subfind {root_info['subfind_id']})",
            color="#f8fafc",
            fontsize=11.5,
            pad=10,
        )
    else:
        ax.axis("off")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=260, facecolor="#000000")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", facecolor="#000000")
    plt.close(fig)
    print(f"Saved {FIG_DIR / (out_stem + '.png')} and .pdf")


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Rendering 256x256 Latent Flow Matching Cosmic Merger Tree on {device}...")
    nodes, root_info = sample_diverse_gnn_tree(device)
    layout_tree_coordinates(nodes)
    node_imgs = generate_256_node_images(nodes, device)
    render_256_tree(nodes, node_imgs, root_info, annotated=False, out_stem="fig_gnn_diffusion_merger_tree_clean")
    render_256_tree(nodes, node_imgs, root_info, annotated=True, out_stem="fig_gnn_diffusion_merger_tree_annotated")


if __name__ == "__main__":
    main()
