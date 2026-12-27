#!/usr/bin/env python3
"""Train 2-Stage Cascaded Conditional Flow Matching (Stage 1: 64x64 Base + Stage 2: 64->128 Super-Res)
on 4,000+ clean dark-sky real MaNGA galaxies (pure FP32 on Apple Silicon MPS)."""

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

from src.cascaded_flow import BaseFlow64, BaseUNet64, SuperResFlow128, SuperResUNet128

DATA_NPZ = ROOT / "data" / "derived" / "manga_cascaded_5k" / "manga_clean_5k.npz"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"

CKPT_S1 = MODELS_DIR / "cascaded_s1_base64.pt"
CKPT_S2 = MODELS_DIR / "cascaded_s2_sr128.pt"


class PairedGalaxyDataset(Dataset):
    def __init__(self, img64: np.ndarray, img128: np.ndarray, cond_norm: np.ndarray):
        self.img64 = img64
        self.img128 = img128
        self.cond = cond_norm.astype(np.float32)

    def __len__(self) -> int:
        return len(self.img64)

    def __getitem__(self, idx: int):
        a64 = self.img64[idx]
        a128 = self.img128[idx]
        k = np.random.randint(0, 4)
        if k:
            a64 = np.rot90(a64, k).copy()
            a128 = np.rot90(a128, k).copy()
        if np.random.rand() < 0.5:
            a64 = np.fliplr(a64).copy()
            a128 = np.fliplr(a128).copy()
        if np.random.rand() < 0.5:
            a64 = np.flipud(a64).copy()
            a128 = np.flipud(a128).copy()
        x64 = torch.from_numpy(a64).permute(2, 0, 1).float() / 127.5 - 1.0
        x128 = torch.from_numpy(a128).permute(2, 0, 1).float() / 127.5 - 1.0
        c = torch.from_numpy(self.cond[idx])
        return x64, x128, c


def save_grid(
    s1_ema: BaseFlow64,
    s2_ema: SuperResFlow128 | None,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    device: torch.device,
    stem: str,
) -> None:
    """Render 5x5 in-distribution MaNGA (log M* x log SFR) grid."""
    # Exact in-distribution MaNGA ranges (5th to 95th percentile!)
    mstars = [9.3, 9.8, 10.3, 10.7, 11.1]
    sfrs = [-2.4, -1.7, -1.2, -0.7, -0.2]

    conds = [[ms, sf, sf - ms] for ms in reversed(mstars) for sf in sfrs]
    c_arr = (np.array(conds, dtype=np.float32) - cond_mean) / cond_std
    c_t = torch.tensor(c_arr, dtype=torch.float32, device=device)

    x64 = s1_ema.sample(c_t, n_steps=50, cfg_scale=2.0, seed=42)
    if s2_ema is not None:
        imgs = s2_ema.sample(x64, c_t, n_steps=35, seed=142).cpu().numpy()
        title_prefix = "Cascaded 64→128 Real-Galaxy Flow Matching"
    else:
        imgs = ((x64.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()
        title_prefix = "Stage-1 64×64 Real-Galaxy Flow Matching"

    fig, axes = plt.subplots(5, 5, figsize=(9.5, 9.5), facecolor="black")
    for idx, ax in enumerate(axes.flat):
        r, col = divmod(idx, 5)
        ax.imshow(np.clip(np.transpose(imgs[idx], (1, 2, 0)), 0, 1))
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
        f"{title_prefix}: $\\log_{{10}}(M_*/M_\\odot)$ vs MaNGA $\\log_{{10}}(\\mathrm{{SFR}})$",
        color="white",
        fontsize=11.0,
        y=0.98,
    )
    fig.supxlabel(r"MaNGA $\log_{10}(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", color="white", fontsize=11, y=0.02)
    fig.supylabel(r"$\log_{10}(M_*\,/\,M_\odot)$", color="white", fontsize=11, x=0.02)
    plt.tight_layout(rect=[0.04, 0.04, 0.99, 0.95])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, facecolor="black")
    if s2_ema is not None:
        fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="black")
    plt.close(fig)
    print(f"Saved grid -> {FIG_DIR / (stem + '.png')}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--s1-epochs", type=int, default=200)
    parser.add_argument("--s2-epochs", type=int, default=60)
    parser.add_argument("--stage", choices=["both", "s1", "s2"], default="both")
    args = parser.parse_args()

    npz = np.load(DATA_NPZ)
    img64 = npz["images_64"]
    img128 = npz["images_128"]
    cond_raw = np.stack([npz["log_mstar"], npz["log_sfr"], npz["log_ssfr"]], axis=1).astype(np.float32)
    cond_mean = cond_raw.mean(axis=0)
    cond_std = np.maximum(cond_raw.std(axis=0), 1e-4)
    cond_norm = (cond_raw - cond_mean) / cond_std

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Cascaded Flow Matching on {device} (FP32) | N={len(img64):,} clean dark-sky MaNGA galaxies", flush=True)

    ds = PairedGalaxyDataset(img64, img128, cond_norm)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- STAGE 1: 64x64 High-Capacity Base ----------------
    s1_model = BaseFlow64(BaseUNet64(cond_in_dim=3, base_dim=64)).to(device)
    s1_ema = copy.deepcopy(s1_model).eval()

    if args.stage in ("both", "s1"):
        loader1 = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
        opt1 = torch.optim.AdamW(s1_model.parameters(), lr=2.2e-4, weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.s1_epochs, eta_min=1e-5)
        t0 = time.time()
        step = 0
        print(f"\n=== Stage 1: Base 64x64 ({args.s1_epochs} epochs, {len(loader1)} steps/ep) ===", flush=True)
        for ep in range(1, args.s1_epochs + 1):
            s1_model.train()
            losses = []
            for x64, _, c in loader1:
                x64, c = x64.to(device), c.to(device)
                opt1.zero_grad(set_to_none=True)
                loss = s1_model.training_loss(x64, c, p_uncond=0.12)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(s1_model.parameters(), 1.0)
                opt1.step()
                step += 1
                decay = min(0.997, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, p in zip(s1_ema.parameters(), s1_model.parameters()):
                        pe.mul_(decay).add_(p, alpha=1.0 - decay)
                losses.append(float(loss.item()))
            sched1.step()
            if ep in (1, 10, 30) or ep % 25 == 0 or ep == args.s1_epochs:
                print(
                    f"  [S1] ep {ep:03d}/{args.s1_epochs} (step {step}) | loss={np.mean(losses):.4f} | {(time.time()-t0)/60:.1f} min",
                    flush=True,
                )
            if ep in (50, 125, args.s1_epochs):
                torch.save(
                    {"ema_state": {k: v.cpu() for k, v in s1_ema.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": 64},
                    CKPT_S1,
                )
                save_grid(s1_ema, None, cond_mean, cond_std, device, f"fig_cascaded_s1_ep{ep}")
    else:
        ck = torch.load(CKPT_S1, map_location=device, weights_only=False)
        s1_ema.load_state_dict(ck["ema_state"])
        s1_ema.eval()

    # ---------------- STAGE 2: 64->128 Super-Resolution ----------------
    if args.stage in ("both", "s2"):
        s2_model = SuperResFlow128(SuperResUNet128(cond_in_dim=3, base_dim=40)).to(device)
        s2_ema = copy.deepcopy(s2_model).eval()
        loader2 = DataLoader(ds, batch_size=24, shuffle=True, drop_last=True)
        opt2 = torch.optim.AdamW(s2_model.parameters(), lr=2.0e-4, weight_decay=1e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.s2_epochs, eta_min=1e-5)
        t0 = time.time()
        step = 0
        print(f"\n=== Stage 2: Super-Res 64->128 ({args.s2_epochs} epochs, {len(loader2)} steps/ep) ===", flush=True)
        for ep in range(1, args.s2_epochs + 1):
            s2_model.train()
            losses = []
            for x64, x128, c in loader2:
                x64, x128, c = x64.to(device), x128.to(device), c.to(device)
                opt2.zero_grad(set_to_none=True)
                loss = s2_model.training_loss(x128, x64, c)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(s2_model.parameters(), 1.0)
                opt2.step()
                step += 1
                decay = min(0.996, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, p in zip(s2_ema.parameters(), s2_model.parameters()):
                        pe.mul_(decay).add_(p, alpha=1.0 - decay)
                losses.append(float(loss.item()))
            sched2.step()
            if ep in (1, 10, 20) or ep % 15 == 0 or ep == args.s2_epochs:
                print(
                    f"  [S2] ep {ep:03d}/{args.s2_epochs} (step {step}) | loss={np.mean(losses):.4f} | {(time.time()-t0)/60:.1f} min",
                    flush=True,
                )
        torch.save(
            {"ema_state": {k: v.cpu() for k, v in s2_ema.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": 40},
            CKPT_S2,
        )
        save_grid(s1_ema, s2_ema, cond_mean, cond_std, device, "fig_diffusion_grid_mstar_sfr")


if __name__ == "__main__":
    main()
