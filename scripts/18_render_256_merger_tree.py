#!/usr/bin/env python3
"""Render NASA/Nature-cover-grade 256x256 Cosmic Merger Tree using Conditional Tree-GNN +
GalaxyFlow256 (SD-VAE Latent Flow Matching on ultra-nearby SDSS DR17 + Legacy DR10 galaxies),
complete with exact Planck15 Redshift (z) / Lookback Time / Cosmic Age timeline axis."""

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
from scipy.integrate import quad
from scipy.ndimage import binary_dilation, gaussian_filter, label
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
GALAXY_FLOW_ROOT = Path("/Users/daiki/Desktop/研究/GalaxyFlow256")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(GALAXY_FLOW_ROOT))

from src.pixel_flow_256 import PixelFlowUNet256, ZeroVAEPixelFlow256

mod11 = import_module("11_render_merger_tree_visual")
mod14 = import_module("14_render_hq_merger_tree")
TreeNode = mod11.TreeNode
layout_tree_coordinates = mod11.layout_tree_coordinates
make_tapered_bezier_ribbon = mod11.make_tapered_bezier_ribbon
sample_diverse_gnn_tree = mod14.sample_diverse_gnn_tree
quantile_align_tng_to_manga = mod14.quantile_align_tng_to_manga

DERIVED_DIR = ROOT / "data" / "derived"
SDSS_12K_OK = GALAXY_FLOW_ROOT / "data" / "derived" / "sdss_12k_clean" / "sdss_12k_ok.parquet"
PIXEL_FLOW_CKPT = GALAXY_FLOW_ROOT / "results" / "models" / "galaxy_pixel_flow_256.pt"
FIG_DIR = ROOT / "figures"

# IllustrisTNG / Planck15 flat LCDM cosmology
H0, OM, OL = 67.74, 0.3089, 0.6911
T_H = 977.792 / H0  # Gyr


def lookback_to_redshift_and_age(t_lb: float) -> tuple[float, float]:
    """Convert lookback time (Gyr) to exact Planck15 redshift z and cosmic age (Gyr)."""
    t0 = T_H * quad(lambda zp: 1.0 / ((1.0 + zp) * np.sqrt(OM * (1.0 + zp) ** 3 + OL)), 0.0, np.inf)[0]
    if t_lb <= 0.0:
        return 0.0, t0
    z = brentq(
        lambda zz: T_H * quad(lambda zp: 1.0 / ((1.0 + zp) * np.sqrt(OM * (1.0 + zp) ** 3 + OL)), 0.0, zz)[0] - t_lb,
        0.0,
        6.0,
    )
    return float(z), float(t0 - t_lb)


def boost_cosmic_vibrance(rgb: np.ndarray, sat: float = 1.15, sharp_amt: float = 0.26) -> np.ndarray:
    """Gentle Hubble/JWST press-release micro-contrast and color vibrance without haloing."""
    blur = gaussian_filter(rgb, sigma=(1.15, 1.15, 0.0))
    out = np.clip(rgb + sharp_amt * (rgb - blur), 0.0, 1.0)
    lum = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2])[:, :, None]
    out = np.clip(lum + sat * (out - lum), 0.0, 1.0)
    return out


@torch.no_grad()
def generate_256_node_images(nodes: list[TreeNode], device: torch.device) -> list[np.ndarray]:
    tng_meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    obs_df = pd.read_parquet(SDSS_12K_OK)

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

    # Mostly dramatic face-on / moderately-inclined spirals (b/a = 0.72-0.90), plus 2 tilted spiral disks
    rng = np.random.default_rng(2030)
    ba_vals = []
    conc_vals = []
    for i, n in enumerate(nodes):
        if n.node_id == 0:
            ba_vals.append(0.86)
            conc_vals.append(2.55)  # Grand massive spiral with golden bulge & sweeping arms
        elif i in (4, 11):
            ba_vals.append(float(rng.uniform(0.52, 0.60)))
            conc_vals.append(float(np.clip(2.25 + 0.35 * ((-10.2 - ssfr_al[i]) / 1.8), 2.00, 2.75)))
        else:
            ba_vals.append(float(rng.uniform(0.74, 0.90)))
            conc_vals.append(float(np.clip(2.15 + 0.45 * ((-10.2 - ssfr_al[i]) / 1.8), 1.95, 2.85)))
    ba_arr = np.array(ba_vals, dtype=np.float32)
    conc_arr = np.array(conc_vals, dtype=np.float32)

    print(f"Using Zero-VAE Pixel-Space checkpoint: {PIXEL_FLOW_CKPT.name} (aligned to {len(obs_df):,} clean galaxies)", flush=True)
    ck = torch.load(PIXEL_FLOW_CKPT, map_location=device, weights_only=False)
    unet = PixelFlowUNet256(cond_in_dim=int(ck["cond_in_dim"]), base_dim=int(ck["base_dim"]))
    model = ZeroVAEPixelFlow256(unet, time_shift=float(ck.get("time_shift", 3.0))).to(device)
    model.load_state_dict(ck["ema_state"])
    model.eval()

    cond_raw = np.stack([m_al, sfr_al, ssfr_al, ba_arr, conc_arr], axis=1).astype(np.float32)
    cond_norm = (cond_raw - ck["cond_mean"]) / ck["cond_std"]

    # Sample 8 candidates per node directly in 256x256 pixel space (Zero VAE!)
    n_cand = 8
    c_rep = torch.tensor(np.repeat(cond_norm, n_cand, axis=0), dtype=torch.float32, device=device)
    sampled = []
    for i in range(0, len(c_rep), 16):
        xb = model.sample(c_rep[i : i + 16], n_steps=60, cfg_scale=1.95, seed=2030 + i)
        sampled.append(xb.permute(0, 2, 3, 1).cpu().numpy())
    imgs_all = np.concatenate(sampled, axis=0).reshape(len(nodes), n_cand, 256, 256, 3)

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
            # Reject rare missing-band purple tint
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
            # Reward rich arm-to-interarm contrast
            arm_contrast = float(np.percentile(gray[44:212, 44:212], 92) - np.percentile(gray[44:212, 44:212], 35))
            sc = 280.0 * sharp + 0.40 * core_peak + 0.35 * arm_contrast - 1.65 * outer_ring
            if sc > best_sc:
                best_sc = sc
                best_rgb = rgb
        if best_rgb is None:
            best_rgb = np.clip(imgs_all[i, 0] * vig[:, :, None], 0.0, 1.0)
        out.append(boost_cosmic_vibrance(best_rgb, sat=1.15, sharp_amt=0.26))
    return out


def soft_rgba_256(rgb: np.ndarray) -> np.ndarray:
    """Connected-component central-galaxy alpha mask: zero stray dots, smooth spiral arm feathering."""
    h, w = rgb.shape[:2]
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - (w - 1) / 2.0) / (w / 2.0)) ** 2 + ((yy - (h - 1) / 2.0) / (h / 2.0)) ** 2)
    rad_mask = np.clip(1.0 - np.clip((r - 0.56) / 0.38, 0.0, 1.0) ** 1.55, 0.0, 1.0)

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lum_s = gaussian_filter(lum, sigma=1.5)

    lbl, _ = label(lum_s > 0.042)
    center_lbls = set(np.unique(lbl[cy - 20 : cy + 20, cx - 20 : cx + 20])) - {0}
    if center_lbls:
        keep = binary_dilation(np.isin(lbl, list(center_lbls)), iterations=8)
        cc_mask = np.clip(gaussian_filter(keep.astype(np.float32), sigma=3.5) * 1.15, 0.0, 1.0)
    else:
        cc_mask = np.ones((h, w), dtype=np.float32)

    alpha = np.clip((lum_s - 0.044) / 0.145, 0.0, 1.0) ** 0.95 * rad_mask * cc_mask
    rgb_clean = np.clip((rgb - 0.014) / 0.986, 0.0, 1.0)
    return np.dstack([rgb_clean, alpha])


def draw_cosmic_backdrop(ax, root_x: float, root_y: float) -> None:
    """Render an atmospheric deep-space nebula glow + realistic faint multi-temperature starfield."""
    ny, nx = 480, 640
    yy, xx = np.mgrid[0:ny, 0:nx]
    xn = xx / (nx - 1.0)
    yn = yy / (ny - 1.0)

    # Subtle deep-indigo cosmic glow around the massive z=0 descendant and central merger basin
    d_root = ((xn - root_x) / 0.36) ** 2 + ((yn - (root_y + 0.06)) / 0.28) ** 2
    d_mid = ((xn - 0.50) / 0.52) ** 2 + ((yn - 0.42) / 0.40) ** 2
    glow = 0.22 * np.exp(-d_root) + 0.09 * np.exp(-d_mid)

    bg = np.zeros((ny, nx, 3), dtype=np.float32)
    bg[:, :, 0] = 0.015 * glow
    bg[:, :, 1] = 0.065 * glow
    bg[:, :, 2] = 0.190 * glow
    ax.imshow(np.clip(bg, 0, 1), extent=[0.0, 1.0, 0.0, 1.0], origin="lower", aspect="auto", zorder=0)

    # Ultra-fine, realistic faint background stars (pinpoint white, ice-blue, warm gold)
    rng = np.random.default_rng(4201)
    n_stars = 260
    sx = rng.uniform(0.02, 0.99, n_stars)
    sy = rng.uniform(0.02, 0.99, n_stars)
    sizes = rng.choice([0.35, 0.65, 1.15, 2.0], size=n_stars, p=[0.55, 0.28, 0.13, 0.04])
    alphas = rng.uniform(0.10, 0.42, n_stars)
    palette = ["#e0f2fe", "#f8fafc", "#bae6fd", "#fef3c7", "#c7d2fe"]
    cols = rng.choice(palette, size=n_stars, p=[0.35, 0.30, 0.15, 0.12, 0.08])
    for x, y, s, a, c in zip(sx, sy, sizes, alphas, cols):
        ax.scatter(x, y, s=s, c=c, alpha=float(a), edgecolors="none", zorder=0.5)


def draw_left_cosmic_timeline(fig, ax_tree, annotated: bool) -> None:
    """Draw a sleek, publication-grade left cosmic timeline showing Redshift z, Lookback Time, and Cosmic Age."""
    # Dedicated sleek left margin axes aligned vertically with ax_tree
    tree_box = ax_tree.get_position()
    ax_tl = fig.add_axes([0.012, tree_box.y0, tree_box.x0 - 0.018, tree_box.height], facecolor="none")
    ax_tl.set_xlim(0.0, 1.0)
    ax_tl.set_ylim(0.0, 1.0)
    ax_tl.axis("off")

    # Vertical glowing timeline rail
    rail_x = 0.94
    for lw, alpha, col in [(5.0, 0.12, "#0284c7"), (2.2, 0.28, "#38bdf8"), (0.9, 0.72, "#7dd3fc")]:
        ax_tl.plot([rail_x, rail_x], [0.06, 0.96], color=col, lw=lw, alpha=alpha, solid_capstyle="round")

    # Downward cosmic-time flow arrowhead at bottom of rail
    ax_tl.annotate(
        "",
        xy=(rail_x, 0.032),
        xytext=(rail_x, 0.085),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color="#7dd3fc", lw=1.2, alpha=0.85),
    )

    # Column header at top of timeline
    ax_tl.text(
        0.86,
        0.985,
        "REDSHIFT",
        color="#38bdf8",
        fontsize=7.6,
        fontweight="bold",
        ha="right",
        va="bottom",
        family="sans-serif",
    )

    # Exact Planck15 epoch ticks matching layout_tree_coordinates: y = 0.11 + 0.83 * (t_lb / 7.0)
    ticks = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    for t_lb in ticks:
        y_pos = 0.11 + 0.83 * (t_lb / 7.0)
        z_val, age_val = lookback_to_redshift_and_age(t_lb)

        # Glowing tick node on rail
        is_major = t_lb in (0.0, 2.0, 4.0, 6.0, 7.0)
        ax_tl.plot([rail_x - (0.07 if is_major else 0.045), rail_x], [y_pos, y_pos], color="#7dd3fc", lw=1.1 if is_major else 0.7, alpha=0.85 if is_major else 0.55)
        ax_tl.scatter([rail_x], [y_pos], s=14 if is_major else 7, color="#e0f2fe", zorder=5, alpha=0.9 if is_major else 0.65)

        # Ultra-faint horizontal epoch hairline across the cosmic canvas
        ax_tree.axhline(y_pos, color="#38bdf8", lw=0.55, ls=(0, (4, 6)), alpha=0.10 if is_major else 0.045, zorder=0.6)

        # Primary label: Redshift z
        z_str = f"z = {z_val:.2f}"
        ax_tl.text(
            0.84,
            y_pos + 0.008,
            z_str,
            color="#f8fafc" if is_major else "#cbd5e1",
            fontsize=9.4 if is_major else 8.1,
            fontweight="bold" if is_major else "normal",
            ha="right",
            va="bottom",
            family="sans-serif",
        )
        # Secondary label: Lookback time & Cosmic age
        if t_lb == 0.0:
            sub_str = f"0 Gyr · Age {age_val:.1f} Gyr"
        elif is_major:
            sub_str = f"{t_lb:.0f} Gyr ago · {age_val:.1f} Gyr"
        else:
            sub_str = f"{t_lb:.0f} Gyr ago"
        ax_tl.text(
            0.84,
            y_pos - 0.004,
            sub_str,
            color="#7dd3fc" if is_major else "#64748b",
            fontsize=6.8 if is_major else 6.3,
            ha="right",
            va="top",
            family="sans-serif",
        )

    # Bottom direction label
    ax_tl.text(
        0.84,
        0.025,
        "Cosmic Time",
        color="#64748b",
        fontsize=6.8,
        style="italic",
        ha="right",
        va="center",
    )


def render_256_tree(nodes: list[TreeNode], node_imgs: list[np.ndarray], root_info: dict, annotated: bool, out_stem: str) -> None:
    fig_w, fig_h = 13.4, 9.8
    # Leave sleek left column (0.00 -> 0.145) for Redshift z / Lookback Time / Cosmic Age axis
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

    # 1. Luminous electric-blue tapered Bezier merger streams + confluence bloom
    for n in nodes:
        if n.parent_id is None:
            continue
        p = nodes[n.parent_id]
        y_start = n.y - 0.015
        y_end = p.y + (0.048 if p.node_id == 0 else 0.018)
        m_scale = np.clip((n.log_mstar - 8.9) / 2.3, 0.25, 1.0)
        w_top = 0.0042 + 0.0092 * m_scale
        cx, cy, poly = make_tapered_bezier_ribbon(n.x, y_start, p.x, y_end, w_top, 0.0007)

        # Multi-layered neon-cyan / electric-blue aura
        for lw, alpha, col in [
            (32, 0.055, "#0c4a6e"),
            (20, 0.10, "#1d4ed8"),
            (11.5, 0.18, "#2563eb"),
            (6.0, 0.28, "#38bdf8"),
            (2.4, 0.42, "#bae6fd"),
        ]:
            ax.plot(cx, cy, color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=1.5)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#b8d4f4", edgecolor="none", alpha=0.86, zorder=2.2))

        # Subtle luminous confluence glow where stream meets descendant
        ax.scatter([p.x], [y_end], s=140 * m_scale, color="#38bdf8", alpha=0.14, edgecolors="none", zorder=2.5)

    # 2. Composite razor-sharp 256x256 galaxies at EXACT 1:1 physical aspect ratio
    for n, rgb in zip(nodes, node_imgs):
        rgba = soft_rgba_256(rgb)
        if n.node_id == 0:
            half_w = 0.098
        else:
            m_frac = np.clip((n.log_mstar - 8.9) / 2.2, 0.0, 1.0)
            t_scale = 0.72 if n.t_lb >= 6.5 else (0.86 if n.t_lb >= 5.2 else 1.0)
            half_w = (0.030 + 0.038 * m_frac) * t_scale
        half_h = half_w * ax_aspect  # Exact 1:1 square on screen -> ZERO squashing!
        extent = [n.x - half_w, n.x + half_w, n.y - half_h, n.y + half_h]
        ax.imshow(rgba, extent=extent, aspect="auto", interpolation="lanczos", zorder=4)

        if annotated:
            if n.node_id == 0:
                z0, _ = lookback_to_redshift_and_age(0.0)
                ax.text(
                    n.x + half_w + 0.015,
                    n.y,
                    f"Descendant ($z={z0:.2f}$)\n$\\log M_\\star = {n.log_mstar:.2f}$\n$\\log\\mathrm{{SFR}} = {n.log_sfr:+.2f}$",
                    color="#f1f5f9",
                    fontsize=8.6,
                    va="center",
                    ha="left",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.32", fc="#081226", ec="#38bdf8", lw=0.85, alpha=0.86),
                )
            elif n.t_lb < 6.7:
                zn, _ = lookback_to_redshift_and_age(n.t_lb)
                ax.text(
                    n.x + half_w * 0.88,
                    n.y,
                    f"$z={zn:.2f}$\n$M_\\star\\!=\\!{n.log_mstar:.1f}$  SFR$\\!=\\!{n.log_sfr:+.1f}$",
                    color="#e2e8f0",
                    fontsize=6.9,
                    va="center",
                    ha="left",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#050b18", ec="#1e3a5f", lw=0.65, alpha=0.78),
                )

    # 3. Header / subtle watermark
    if annotated:
        fig.text(
            0.565,
            0.962,
            f"Conditional Baryonic Merger Tree — Tree-GNN × Zero-VAE GalaxyFlow256  (TNG100-1 Subfind {root_info['subfind_id']})",
            color="#f8fafc",
            fontsize=11.6,
            fontweight="bold",
            ha="center",
            va="center",
        )
    else:
        fig.text(
            0.978,
            0.018,
            "Conditional Tree-GNN (IllustrisTNG)  ×  Zero-VAE GalaxyFlow256 (SDSS DR17 + Legacy DR10)",
            color="#64748b",
            fontsize=7.6,
            ha="right",
            va="bottom",
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=260, facecolor="#02040a")
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", facecolor="#02040a")
    plt.close(fig)
    print(f"Saved {FIG_DIR / (out_stem + '.png')} and .pdf", flush=True)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Rendering NASA/Nature-grade 256x256 Cosmic Merger Tree on {device}...", flush=True)
    nodes, root_info = sample_diverse_gnn_tree(device)
    layout_tree_coordinates(nodes)
    node_imgs = generate_256_node_images(nodes, device)
    render_256_tree(nodes, node_imgs, root_info, annotated=False, out_stem="fig_gnn_diffusion_merger_tree_clean")
    render_256_tree(nodes, node_imgs, root_info, annotated=True, out_stem="fig_gnn_diffusion_merger_tree_annotated")


if __name__ == "__main__":
    main()
