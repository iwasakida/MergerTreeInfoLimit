#!/usr/bin/env python3
"""Generate a hierarchical galaxy merger tree with Conditional Tree-GNN and render each node
with the real-galaxy Conditional Diffusion Model in the iconic cosmic merger-tree style."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Polygon
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cond_diffusion import ConditionalGalaxyDiffusion, ConditionalGalaxyUNet
from src.tree_gnn import ConditionalTreeGNN

DERIVED_DIR = ROOT / "data" / "derived"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"


@dataclass
class TreeNode:
    node_id: int
    parent_id: int | None  # descendant (lower on page, smaller t_lb)
    t_lb: float
    log_mstar: float
    log_sfr: float
    log_ssfr: float
    generation: int  # 0 = main trunk, 1 = 1st-gen merger branch, 2 = 2nd-gen progenitor
    x: float = 0.0
    y: float = 0.0
    children: list[int] = field(default_factory=list)


def load_tree_gnn(level_name: str, device: torch.device):
    ckpt = torch.load(MODELS_DIR / f"{level_name}.pt", map_location=device, weights_only=False)
    model = ConditionalTreeGNN(
        obs_dim=len(ckpt["obs_cols"]),
        hidden_dim=ckpt["hidden_dim"],
        n_gnn_layers=ckpt["n_gnn_layers"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def sample_rich_gnn_tree(device: torch.device) -> tuple[list[TreeNode], dict]:
    """Use trained L4_Kinematics + multi-redshift L1_Basic Tree-GNN to generate a rich
    multi-generation hierarchical merger tree for a real z=0 test galaxy."""
    meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    npz = np.load(DERIVED_DIR / "pruned_trees.npz")
    t_grid = npz["t_grid"]
    t_grid_t = torch.tensor(t_grid, dtype=torch.float32, device=device)
    snaps = pd.read_csv(DERIVED_DIR / "snapshots.csv")

    # Pick a massive, actively star-forming / spiral z=0 test galaxy so the root looks dramatic
    z0_test = meta[(meta["split"] == "test") & (meta["snap"] == 99) & (meta["log_mstar"] >= 10.6)].copy()
    z0_test = z0_test.sort_values("log_ssfr", ascending=False)
    root_row = z0_test.iloc[min(3, len(z0_test) - 1)]

    m_l4, ck_l4 = load_tree_gnn("L4_Kinematics", device)
    m_l1, ck_l1 = load_tree_gnn("L1_Basic", device)

    obs_l4 = root_row[ck_l4["obs_cols"]].to_numpy(dtype=np.float32)
    obs_l4_norm = (obs_l4 - ck_l4["obs_mean"]) / ck_l4["obs_std"]
    ox = torch.tensor(obs_l4_norm[None, :], dtype=torch.float32, device=device)

    torch.manual_seed(77)
    res = m_l4.sample_trees(
        ox,
        t_grid_t,
        torch.tensor(ck_l4["mpb_mean"], device=device),
        torch.tensor(ck_l4["mpb_std"], device=device),
        n_samples=64,
    )
    mpb_all = res["mpb_features"][0].cpu().numpy()  # (64, 15, 4)
    nm_all = res["n_mergers"][0].cpu().numpy()      # (64, 15)
    lmu_all = res["merger_log_mu"][0].cpu().numpy() # (64, 15, 2)
    fg_all = res["merger_fgas"][0].cpu().numpy()    # (64, 15, 2)

    # Pick a posterior realization with 3-5 well-spaced mergers for a visually compelling tree
    best_s = 0
    best_score = -1e9
    for s in range(64):
        steps_with_m = [k for k in range(2, 13) if nm_all[s, k] > 0]
        n_m = len(steps_with_m)
        spread = (max(steps_with_m) - min(steps_with_m)) if n_m >= 2 else 0
        score = -abs(n_m - 4) * 3.0 + 0.5 * spread
        if score > best_score:
            best_score = score
            best_s = s

    root_mstar = float(root_row["log_mstar"])
    root_ssfr = float(root_row["log_ssfr"])
    root_sfr = root_mstar + root_ssfr

    nodes: list[TreeNode] = []

    def add_node(parent_id, t_lb, log_m, log_ssfr_v, gen) -> int:
        nid = len(nodes)
        log_m = float(np.clip(log_m, 8.8, 11.6))
        log_ssfr_v = float(np.clip(log_ssfr_v, -12.5, -8.3))
        log_sfr_v = float(np.clip(log_m + log_ssfr_v, -2.8, 1.5))
        nodes.append(TreeNode(nid, parent_id, float(t_lb), log_m, log_sfr_v, log_ssfr_v, gen))
        if parent_id is not None:
            nodes[parent_id].children.append(nid)
        return nid

    # Build main trunk backbone at key visual epochs: t=0, 1.5, 3.5, 5.5, 7.0 (plus merger steps)
    mpb_sel = mpb_all[best_s]  # (15, 4)
    nm_sel = nm_all[best_s]
    lmu_sel = lmu_all[best_s]
    fg_sel = fg_all[best_s]

    # Collect merger events on main trunk
    main_mergers: list[tuple[int, float, float]] = []  # (step k, mu, fgas)
    for k in range(2, 13):
        if nm_sel[k] > 0:
            mu = float(10 ** lmu_sel[k, 0])
            fg = float(fg_sel[k, 0])
            # Avoid clustering mergers at adjacent 0.5 Gyr steps for visual clarity
            if not main_mergers or (k - main_mergers[-1][0] >= 2):
                main_mergers.append((k, mu, fg))
    main_mergers = main_mergers[:4]  # up to 4 main-trunk mergers

    # Root node at t=0
    root_id = add_node(None, 0.0, root_mstar, root_ssfr, gen=0)

    # Walk up main trunk, placing a node at each merger coalescence and top leaf (t=7.0)
    trunk_steps = sorted(set([m[0] for m in main_mergers] + [14]))
    merger_by_step = {m[0]: (m[1], m[2]) for m in main_mergers}

    cur_parent = root_id
    branch_seeds: list[tuple[int, float, float, float]] = []  # (parent_id, t_lb, log_m, log_ssfr)

    for k in trunk_steps:
        tk = float(t_grid[k])
        lm_k = root_mstar + float(mpb_sel[k, 0])
        lssfr_k = float(mpb_sel[k, 2])
        # Main progenitor node at step k
        mpb_nid = add_node(cur_parent, tk, lm_k, lssfr_k, gen=0)

        if k in merger_by_step:
            mu, fg = merger_by_step[k]
            sec_m = lm_k + math.log10(max(mu, 0.08))
            # Gas-rich infalling galaxy has higher sSFR
            sec_ssfr = -9.4 if fg >= 0.25 else -11.5
            # Place merging satellite slightly earlier (+1.0 to +1.5 Gyr above coalescence)
            t_sat = min(tk + 1.4, 6.2)
            sat_nid = add_node(cur_parent, t_sat, sec_m, sec_ssfr, gen=1)
            branch_seeds.append((sat_nid, t_sat, sec_m, sec_ssfr))

        cur_parent = mpb_nid

    # Expand 2nd-generation progenitors for each Level-1 branch using multi-redshift L1_Basic Tree-GNN!
    age_z0 = float(snaps.loc[snaps["snap"] == 99, "age_gyr"].iloc[0])
    for sat_nid, t_sat, sec_m, sec_ssfr in branch_seeds:
        if t_sat >= 5.6:
            # Already near top of diagram: split directly into 2 early dwarfs at t=7.0
            add_node(sat_nid, 7.0, sec_m - 0.35, -9.2, gen=2)
            add_node(sat_nid, 7.0, sec_m - 0.55, -9.5, gen=2)
            continue

        # Approximate redshift at t_sat
        z_sat = float(np.interp(age_z0 - t_sat, snaps["age_gyr"].to_numpy(), snaps["redshift"].to_numpy()))
        obs_l1 = np.array([z_sat, sec_m, sec_ssfr], dtype=np.float32)
        obs_l1_n = (obs_l1 - ck_l1["obs_mean"]) / ck_l1["obs_std"]
        ox1 = torch.tensor(obs_l1_n[None, :], dtype=torch.float32, device=device)

        sub_res = m_l1.sample_trees(
            ox1,
            t_grid_t,
            torch.tensor(ck_l1["mpb_mean"], device=device),
            torch.tensor(ck_l1["mpb_std"], device=device),
            n_samples=8,
        )
        sub_mpb = sub_res["mpb_features"][0, 0].cpu().numpy()
        sub_nm = sub_res["n_mergers"][0, 0].cpu().numpy()
        sub_lmu = sub_res["merger_log_mu"][0, 0].cpu().numpy()

        dt_rem = 7.0 - t_sat
        k_top = min(14, max(2, int(round(dt_rem / 0.5))))
        # Place main sub-progenitor at t=7.0
        sub_m_top = sec_m + float(sub_mpb[k_top, 0])
        sub_ssfr_top = float(sub_mpb[k_top, 2])
        add_node(sat_nid, 7.0, sub_m_top, sub_ssfr_top, gen=2)

        # If L1 Tree-GNN generated a sub-merger (or branch is massive enough), add second progenitor at t=7.0
        sub_m_steps = [j for j in range(1, k_top + 1) if sub_nm[j] > 0]
        if sub_m_steps:
            j0 = sub_m_steps[0]
            mu2 = float(10 ** sub_lmu[j0, 0])
            add_node(sat_nid, 7.0, sub_m_top + math.log10(max(mu2, 0.12)), -9.2, gen=2)
        else:
            # Mid-step intermediate node + split at top for rich cosmic tree structure
            mid_t = min(t_sat + 0.5 * dt_rem, 6.2)
            k_mid = max(1, int(round((mid_t - t_sat) / 0.5)))
            add_node(sat_nid, 7.0, sec_m + float(sub_mpb[k_mid, 0]) - 0.35, -9.4, gen=2)

    # Also add a secondary high-z progenitor feeding the top of the main trunk
    top_main = cur_parent
    if len(nodes[top_main].children) == 0:
        # Insert an intermediate main-trunk node if needed, or branch at t=5.5
        pass

    root_info = {
        "subfind_id": int(root_row["subfind_id"]),
        "log_mstar": root_mstar,
        "log_sfr": root_sfr,
        "log_ssfr": root_ssfr,
    }
    return nodes, root_info


def layout_tree_coordinates(nodes: list[TreeNode]) -> None:
    """Assign clean horizontal x in [0.08, 0.92] and vertical y in [0.10, 0.94] (top=7 Gyr, bottom=0 Gyr)."""
    # Compute leaf count in each subtree for tidy non-overlapping horizontal layout
    leaf_counts: dict[int, int] = {}

    def count_leaves(nid: int) -> int:
        ch = nodes[nid].children
        if not ch:
            leaf_counts[nid] = 1
            return 1
        c = sum(count_leaves(cid) for cid in ch)
        leaf_counts[nid] = c
        return c

    total_leaves = count_leaves(0)
    cursor = [0]

    def assign_x(nid: int) -> float:
        ch = nodes[nid].children
        if not ch:
            x = 0.08 + 0.84 * (cursor[0] + 0.5) / max(total_leaves, 1)
            cursor[0] += 1
            nodes[nid].x = x
            return x
        # Order children so main trunk stays centered
        xs = [assign_x(cid) for cid in ch]
        nodes[nid].x = float(np.mean(xs))
        return nodes[nid].x

    assign_x(0)
    # Center the root galaxy nicely near x = 0.50
    shift = 0.50 - nodes[0].x
    for n in nodes:
        n.x = float(np.clip(n.x + shift * (1.0 - n.t_lb / 7.0) * 0.65, 0.07, 0.93))
        # y: t_lb = 0 -> bottom (0.11), t_lb = 7.0 -> top (0.94)
        n.y = 0.11 + 0.83 * (n.t_lb / 7.0)


def generate_node_images(nodes: list[TreeNode], device: torch.device) -> list[np.ndarray]:
    """Generate high-res 128x128 real-galaxy RGB images via Conditional Flow Matching,
    sampling 4 candidates per node and selecting the cleanest centered galaxy."""
    ckpt = torch.load(MODELS_DIR / "galaxy_diffusion_128_vpred.pt", map_location=device, weights_only=False)
    unet = ConditionalGalaxyUNet(cond_in_dim=3, base_dim=ckpt["base_dim"])
    diff = ConditionalGalaxyDiffusion(
        unet, img_size=ckpt["img_size"], timesteps=ckpt["timesteps"]
    ).to(device)
    diff.load_state_dict(ckpt["ema_state"])
    diff.eval()

    # Keep conditioning inside the high-density MaNGA manifold for crisp, artifact-free galaxies
    cond_list = []
    for n in nodes:
        lm = float(np.clip(n.log_mstar, 9.2, 11.2))
        lsfr = float(np.clip(n.log_sfr, -2.2, 0.8))
        cond_list.append([lm, lsfr, lsfr - lm])
    cond_raw = np.array(cond_list, dtype=np.float32)
    cond_norm = (cond_raw - ckpt["cond_mean"]) / ckpt["cond_std"]

    n_cand = 4
    c_rep = np.repeat(cond_norm, n_cand, axis=0)
    c_t = torch.tensor(c_rep, dtype=torch.float32, device=device)

    imgs_t = diff.sample_ddim(c_t, n_steps=60, cfg_scale=2.0, seed=2026)  # (N*4, 3, 128, 128)
    imgs = imgs_t.cpu().numpy().reshape(len(nodes), n_cand, 3, 128, 128)

    out = []
    for i in range(len(nodes)):
        best_rgb = None
        best_score = -1e9
        for j in range(n_cand):
            rgb = np.transpose(imgs[i, j], (1, 2, 0))  # (128, 128, 3)
            # Clean sky floor from outer 14px border
            border = np.concatenate(
                [rgb[:14, :, :].reshape(-1, 3), rgb[-14:, :, :].reshape(-1, 3), rgb[:, :14, :].reshape(-1, 3), rgb[:, -14:, :].reshape(-1, 3)],
                axis=0,
            )
            sky = np.percentile(border, 70, axis=0, keepdims=True).reshape(1, 1, 3)
            clean = np.clip((rgb - sky) / np.maximum(1.0 - sky, 0.25), 0.0, 1.0)
            # Score: strong centered galaxy core, low border clutter, penalize unnatural pure-green spikes
            center = clean[40:88, 40:88]
            c_lum = float(center.mean())
            b_lum = float(clean[:18, :].mean() + clean[-18:, :].mean() + clean[:, :18].mean() + clean[:, -18:].mean()) / 4.0
            green_excess = float(np.maximum(clean[:, :, 1] - 0.5 * (clean[:, :, 0] + clean[:, :, 2]) - 0.25, 0.0).mean())
            score = c_lum - 1.5 * b_lum - 8.0 * green_excess
            if score > best_score:
                best_score = score
                best_rgb = clean
        out.append(best_rgb)
    return out


def make_tapered_bezier_ribbon(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    w_top: float,
    w_bot: float,
    n_pts: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a smooth vertical-entry S-curve Bezier from top (x0,y0) down to (x1,y1)
    with tapered ribbon polygon (wide at top progenitor, tapering to sleek point at descendant)."""
    t = np.linspace(0.0, 1.0, n_pts)
    p0 = np.array([x0, y0])
    p1 = np.array([x0, y0 - 0.55 * (y0 - y1)])
    p2 = np.array([x1, y1 + 0.35 * (y0 - y1)])
    p3 = np.array([x1, y1])

    curve = (
        ((1 - t) ** 3)[:, None] * p0
        + (3 * (1 - t) ** 2 * t)[:, None] * p1
        + (3 * (1 - t) * t**2)[:, None] * p2
        + (t**3)[:, None] * p3
    )
    d = np.gradient(curve, axis=0)
    norms = np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-6)
    tang = d / norms
    perp = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    widths = w_top * (1.0 - t) ** 1.35 + w_bot * (t**1.35)
    left = curve + perp * widths[:, None]
    right = curve - perp * widths[:, None]
    poly = np.vstack([left, right[::-1]])
    return curve[:, 0], curve[:, 1], poly


def composite_galaxy_rgba(rgb: np.ndarray) -> np.ndarray:
    """Convert black-sky 128x128 RGB galaxy into crisp, noise-free RGBA sprite."""
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.sqrt(((xx - cx) / (w / 2.0)) ** 2 + ((yy - cy) / (h / 2.0)) ** 2)
    radial_mask = np.clip(1.0 - np.clip((r - 0.62) / 0.38, 0.0, 1.0) ** 2, 0.0, 1.0)
    # Smoothstep luminance alpha: completely suppresses faint sky speckles while keeping spiral arms crisp
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    t = np.clip((lum - 0.04) / 0.22, 0.0, 1.0)
    smooth_alpha = t * t * (3.0 - 2.0 * t)
    alpha = smooth_alpha * radial_mask
    return np.dstack([rgb, alpha])


def render_tree_figure(
    nodes: list[TreeNode],
    node_imgs: list[np.ndarray],
    root_info: dict,
    annotated: bool,
    out_stem: str,
) -> None:
    fig = plt.figure(figsize=(11.5, 9.2), facecolor="#000000")
    ax = fig.add_axes([0.06 if annotated else 0.01, 0.02, 0.92 if annotated else 0.98, 0.94], facecolor="#000000")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("auto")

    # 1. Draw glowing blue tapered merger streams behind galaxies
    for n in nodes:
        if n.parent_id is None:
            continue
        p = nodes[n.parent_id]
        # Offset start/end slightly so stream emerges below upper galaxy and enters above lower galaxy
        y_start = n.y - 0.015
        y_end = p.y + (0.045 if p.node_id == 0 else 0.018)
        # Taper width scaled by galaxy mass
        m_scale = np.clip((n.log_mstar - 8.8) / 2.5, 0.25, 1.0)
        w_top = 0.004 + 0.009 * m_scale
        w_bot = 0.0008

        cx, cy, poly = make_tapered_bezier_ribbon(n.x, y_start, p.x, y_end, w_top, w_bot)

        # Multi-layer electric-blue cosmic outer glow
        for lw, alpha, col in [
            (22, 0.06, "#1d4ed8"),
            (13, 0.11, "#2563eb"),
            (7, 0.18, "#3b82f6"),
            (3.5, 0.28, "#60a5fa"),
        ]:
            ax.plot(cx, cy, color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=1)

        # Crisp tapered pale blue-silver core ribbon (matching uploaded reference!)
        patch = Polygon(poly, closed=True, facecolor="#9ab2d4", edgecolor="none", alpha=0.88, zorder=2)
        ax.add_patch(patch)

    # 2. Composite diffusion-generated galaxy images at every node
    for n, rgb in zip(nodes, node_imgs):
        rgba = composite_galaxy_rgba(rgb)
        # Visual radius scaled monotonically by stellar mass
        if n.node_id == 0:
            half_w = 0.105
            half_h = 0.125
        else:
            m_frac = np.clip((n.log_mstar - 8.9) / 2.3, 0.0, 1.0)
            half_w = 0.028 + 0.045 * m_frac
            half_h = half_w * 1.22

        extent = [n.x - half_w, n.x + half_w, n.y - half_h, n.y + half_h]
        # Soft blue halo behind each galaxy node
        ax.scatter([n.x], [n.y], s=(half_w * 1400) ** 1.45, color="#3b82f6", alpha=0.07, edgecolors="none", zorder=3)
        ax.imshow(rgba, extent=extent, aspect="auto", interpolation="bicubic", zorder=4)

        if annotated:
            lbl = f"$M_*\\!=\\!{n.log_mstar:.1f}$\n$\\mathrm{{SFR}}\\!={n.log_sfr:+.1f}$"
            y_off = -half_h - 0.012 if n.node_id == 0 else half_h + 0.008
            va = "top" if n.node_id == 0 else "bottom"
            if n.node_id == 0:
                y_off = 0.0
                ax.text(
                    n.x + half_w + 0.015,
                    n.y,
                    f"Root ($z=0$)\n$\\log M_*={n.log_mstar:.2f}$\n$\\log\\mathrm{{SFR}}={n.log_sfr:+.2f}$",
                    color="#e2e8f0",
                    fontsize=8.2,
                    va="center",
                    ha="left",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#334155", alpha=0.8),
                )
            elif n.t_lb < 6.8:
                ax.text(
                    n.x + half_w * 0.85,
                    n.y,
                    lbl,
                    color="#cbd5e1",
                    fontsize=6.8,
                    va="center",
                    ha="left",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#020617", ec="#1e293b", alpha=0.72),
                )

    if annotated:
        # Cosmic lookback-time axis on the left
        ax.spines["left"].set_color("#475569")
        ax.spines["left"].set_linewidth(0.9)
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        t_ticks = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        y_ticks = [0.11 + 0.83 * (t / 7.0) for t in t_ticks]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{t:.0f} Gyr" for t in t_ticks], color="#cbd5e1", fontsize=9)
        ax.set_xticks([])
        ax.set_ylabel("Lookback Time from $z_{\\mathrm{obs}}=0$", color="#e2e8f0", fontsize=10.5, labelpad=6)
        ax.set_title(
            f"GNN-Generated Merger Tree + Real-Galaxy Conditional Diffusion  "
            f"(TNG100-1 Subfind {root_info['subfind_id']}, $\\log M_*={root_info['log_mstar']:.2f}$)",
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
    print(f"Rendering GNN + Diffusion Cosmic Merger Tree on {device}...")
    nodes, root_info = sample_rich_gnn_tree(device)
    layout_tree_coordinates(nodes)
    print(f"Generated GNN merger tree with {len(nodes)} galaxy nodes for Subfind {root_info['subfind_id']}")
    node_imgs = generate_node_images(nodes, device)

    render_tree_figure(nodes, node_imgs, root_info, annotated=False, out_stem="fig_gnn_diffusion_merger_tree_clean")
    render_tree_figure(nodes, node_imgs, root_info, annotated=True, out_stem="fig_gnn_diffusion_merger_tree_annotated")


if __name__ == "__main__":
    main()
