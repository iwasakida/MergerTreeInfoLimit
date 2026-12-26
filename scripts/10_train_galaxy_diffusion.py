#!/usr/bin/env python3
"""Train 128x128 Conditional Flow Matching (Rectified Flow, FP32 MPS) on crisp real MaNGA galaxies."""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cond_diffusion import ConditionalGalaxyDiffusion, ConditionalGalaxyUNet

DIFF_DIR = ROOT / "data" / "derived" / "manga_diffusion_128"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
CKPT_PATH = RESULTS_DIR / "models" / "galaxy_diffusion_128_vpred.pt"


class RealGalaxyDataset(Dataset):
    def __init__(self, images_uint8: np.ndarray, cond_norm: np.ndarray):
        self.images = images_uint8  # (N, 128, 128, 3)
        self.cond = cond_norm.astype(np.float32)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        k = np.random.randint(0, 4)
        if k:
            img = np.rot90(img, k).copy()
        if np.random.rand() < 0.5:
            img = np.fliplr(img).copy()
        if np.random.rand() < 0.5:
            img = np.flipud(img).copy()
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0
        c = torch.from_numpy(self.cond[idx])
        return x, c


def save_conditioning_grid(
    ema_model: ConditionalGalaxyDiffusion,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    device: torch.device,
    tag: str = "",
) -> None:
    mstars = [9.2, 9.8, 10.3, 10.8, 11.3]
    sfrs = [-2.5, -1.5, -0.7, 0.0, 0.7]

    conds = []
    for ms in reversed(mstars):
        for sf in sfrs:
            conds.append([ms, sf, sf - ms])
    c_arr = (np.array(conds, dtype=np.float32) - cond_mean) / cond_std
    c_t = torch.tensor(c_arr, dtype=torch.float32, device=device)

    imgs = ema_model.sample_ddim(c_t, n_steps=50, cfg_scale=2.2, seed=42).cpu().numpy()

    fig, axes = plt.subplots(5, 5, figsize=(9.5, 9.5), facecolor="black")
    for idx, ax in enumerate(axes.flat):
        r, col = divmod(idx, 5)
        img = np.transpose(imgs[idx], (1, 2, 0))
        ax.imshow(np.clip(img, 0, 1))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e1e1e")
            sp.set_linewidth(0.5)
        if r == 4:
            ax.set_xlabel(f"{sfrs[col]:+.1f}", color="white", fontsize=9.5)
        if col == 0:
            ax.set_ylabel(f"{list(reversed(mstars))[r]:.1f}", color="white", fontsize=9.5)

    fig.suptitle(
        "128×128 Conditional Flow Matching Real-Style Galaxies: $\\log_{10}(M_*/M_\\odot)$ vs $\\log_{10}(\\mathrm{SFR}/M_\\odot\\,\\mathrm{yr}^{-1})$",
        color="white",
        fontsize=11.0,
        y=0.98,
    )
    fig.supxlabel(r"$\log_{10}(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", color="white", fontsize=11, y=0.02)
    fig.supylabel(r"$\log_{10}(M_*\,/\,M_\odot)$", color="white", fontsize=11, x=0.02)
    plt.tight_layout(rect=[0.04, 0.04, 0.99, 0.95])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"fig_diffusion_grid_mstar_sfr{tag}"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, facecolor="black")
    if tag == "":
        fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="black")
    plt.close(fig)
    print(f"Saved conditioning grid -> {FIG_DIR / (stem + '.png')}", flush=True)


def save_ckpt(ema_model, cond_mean, cond_std) -> None:
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()},
            "cond_mean": cond_mean,
            "cond_std": cond_std,
            "base_dim": 48,
            "img_size": 128,
            "timesteps": 1000,
        },
        CKPT_PATH,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    args = parser.parse_args()

    npz = np.load(DIFF_DIR / "manga_dataset_128.npz")
    images = npz["images"]
    cond_raw = np.stack([npz["log_mstar"], npz["log_sfr"], npz["log_ssfr"]], axis=1).astype(np.float32)
    cond_mean = cond_raw.mean(axis=0)
    cond_std = np.maximum(cond_raw.std(axis=0), 1e-4)
    cond_norm = (cond_raw - cond_mean) / cond_std

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Pure FP32 on MPS -> 100% numerically stable (no FP16 NaN/overflow!)
    print(
        f"Training 128x128 Conditional Flow Matching on {device} (FP32) | "
        f"N={len(images)} crisp MaNGA galaxies | epochs={args.epochs} | bs={args.batch_size}",
        flush=True,
    )

    ds = RealGalaxyDataset(images, cond_norm)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    unet = ConditionalGalaxyUNet(cond_in_dim=3, base_dim=48)
    model = ConditionalGalaxyDiffusion(unet, img_size=128, timesteps=1000).to(device)
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    t0 = time.time()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, c in loader:
            x, c = x.to(device), c.to(device)
            opt.zero_grad(set_to_none=True)
            loss = model.training_loss(x, c, p_uncond=0.12)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1

            ema_decay = min(0.995, (1 + step) / (10 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
            losses.append(float(loss.item()))
        sched.step()

        if ep in (1, 5, 10) or ep % 20 == 0 or ep == args.epochs:
            print(
                f"  ep {ep:03d}/{args.epochs} (step {step}) | loss={np.mean(losses):.4f} | elapsed={(time.time()-t0)/60:.1f} min",
                flush=True,
            )
        if ep in (20, 60, 110) and ep < args.epochs:
            save_ckpt(ema_model, cond_mean, cond_std)
            save_conditioning_grid(ema_model, cond_mean, cond_std, device, tag=f"_ep{ep}")

    save_ckpt(ema_model, cond_mean, cond_std)
    print(f"Saved final 128x128 Flow Matching checkpoint -> {CKPT_PATH}", flush=True)
    save_conditioning_grid(ema_model, cond_mean, cond_std, device, tag="")


if __name__ == "__main__":
    main()
