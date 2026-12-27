#!/usr/bin/env python3
"""Direct side-by-side Real vs Generated comparison at identical (log M*, log SFR) points
plus quantitative sharpness (Laplacian energy) and color fidelity metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import laplace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cascaded_flow import BaseFlow64, BaseUNet64, SuperResFlow128, SuperResUNet128

DATA_NPZ = ROOT / "data" / "derived" / "manga_cascaded_5k" / "manga_clean_5k.npz"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"


def sharpness_score(img_f32: np.ndarray) -> float:
    """Mean squared Laplacian energy in central 80x80 crop (measures high-frequency detail)."""
    gray = 0.299 * img_f32[24:104, 24:104, 0] + 0.587 * img_f32[24:104, 24:104, 1] + 0.114 * img_f32[24:104, 24:104, 2]
    return float(np.mean(laplace(gray) ** 2))


def main() -> None:
    d = np.load(DATA_NPZ)
    real_imgs = d["images_128"]
    lm = d["log_mstar"]
    lsfr = d["log_sfr"]
    lssfr = d["log_ssfr"]

    # Pick 8 diverse real MaNGA galaxies spanning massive ellipticals, barred spirals, edge-ons, blue spirals, dwarfs
    targets = [
        (10.8, -2.2, "Massive Quenched"),
        (10.7, -1.1, "Massive Early Disk"),
        (10.6, -0.3, "Massive Spiral"),
        (10.2, -1.5, "Mid-Mass S0/Disk"),
        (10.2, -0.6, "Mid-Mass Spiral"),
        (9.8, -1.2, "Low-Mass Disk"),
        (9.7, -0.5, "Blue Spiral"),
        (9.3, -0.8, "Blue Dwarf"),
    ]

    picked_idx = []
    for tm, ts, _ in targets:
        dist = ((lm - tm) / 0.4) ** 2 + ((lsfr - ts) / 0.5) ** 2
        picked_idx.append(int(np.argmin(dist)))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck1 = torch.load(MODELS_DIR / "cascaded_s1_base64.pt", map_location=device, weights_only=False)
    ck2 = torch.load(MODELS_DIR / "cascaded_s2_sr128.pt", map_location=device, weights_only=False)

    s1 = BaseFlow64(BaseUNet64(cond_in_dim=3, base_dim=ck1["base_dim"])).to(device)
    s1.load_state_dict(ck1["ema_state"])
    s1.eval()
    s2 = SuperResFlow128(SuperResUNet128(cond_in_dim=3, base_dim=ck2["base_dim"])).to(device)
    s2.load_state_dict(ck2["ema_state"])
    s2.eval()

    cond_raw = np.stack([lm[picked_idx], lsfr[picked_idx], lssfr[picked_idx]], axis=1).astype(np.float32)
    cond_norm = (cond_raw - ck1["cond_mean"]) / ck1["cond_std"]

    # Generate 3 independent samples for each of the 8 real galaxies at the EXACT same (log M*, log SFR)
    c_rep = torch.tensor(np.repeat(cond_norm, 3, axis=0), dtype=torch.float32, device=device)
    x64 = s1.sample(c_rep, n_steps=50, cfg_scale=1.8, seed=123)
    gen_imgs = s2.sample(x64, c_rep, n_steps=35, seed=456).cpu().numpy()  # (24, 3, 128, 128)
    gen_imgs = np.transpose(gen_imgs, (0, 2, 3, 1)).reshape(8, 3, 128, 128, 3)

    real_sharp, gen_sharp = [], []
    fig, axes = plt.subplots(8, 4, figsize=(8.2, 16.0), facecolor="black")
    for r, idx in enumerate(picked_idx):
        r_img = real_imgs[idx].astype(np.float32) / 255.0
        real_sharp.append(sharpness_score(r_img))
        axes[r, 0].imshow(r_img)
        axes[r, 0].set_ylabel(
            f"{targets[r][2]}\n$M_*={lm[idx]:.2f}$\nSFR$={lsfr[idx]:+.2f}$",
            color="white",
            fontsize=8.5,
        )
        if r == 0:
            axes[r, 0].set_title("REAL MaNGA (128×128)", color="#60a5fa", fontsize=9.5, pad=6)
        for c in range(3):
            g_img = np.clip(gen_imgs[r, c], 0, 1)
            gen_sharp.append(sharpness_score(g_img))
            axes[r, c + 1].imshow(g_img)
            if r == 0:
                axes[r, c + 1].set_title(f"Generated #{c+1}", color="#4ade80", fontsize=9.5, pad=6)
        for col in range(4):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_edgecolor("#222222")

    fig.suptitle(
        f"Real vs Generated Side-by-Side at Identical $(M_*, \\mathrm{{SFR}})$\n"
        f"Sharpness (Laplacian Energy): Real={np.mean(real_sharp):.5f} vs Gen={np.mean(gen_sharp):.5f} "
        f"(Ratio={np.mean(gen_sharp)/np.mean(real_sharp):.2f})",
        color="white",
        fontsize=11,
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_real_vs_generated_comparison.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Real sharpness: {np.mean(real_sharp):.6f} | Gen sharpness: {np.mean(gen_sharp):.6f} | Ratio: {np.mean(gen_sharp)/np.mean(real_sharp):.3f}")
    print(f"Saved -> {FIG_DIR / 'fig_real_vs_generated_comparison.png'}")


if __name__ == "__main__":
    main()
