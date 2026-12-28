#!/usr/bin/env python3
"""Train 256x256 Latent Conditional Flow Matching on ~5,000+ ultra-nearby SDSS DR17 + Legacy DR10/DR9
galaxies (Re >= 7.5", exact MPA-JHU M* & SFR, tightly framed, star-free), oversampling the largest
Hubble-crisp nearby galaxies (Re >= 12") with 8x dihedral views."""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL
from PIL import Image
from scipy.ndimage import laplace
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.latent_flow_256 import LatentFlowMatching256, LatentUNet32, VAE_SCALE

DATA_DIR = ROOT / "data" / "derived" / "sdss_nearby_256"
IMG_DIR = DATA_DIR / "images"
LATENTS_NPZ = DATA_DIR / "sdss_nearby_256_latents.npz"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"
INIT_CKPT = MODELS_DIR / "latent_flow_256_crisp.pt"
OUT_CKPT = MODELS_DIR / "latent_flow_256_nearby.pt"


def encode_nearby_latents(device: torch.device) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    ok_df = pd.read_parquet(DATA_DIR / "sdss_nearby_ok.parquet")
    if LATENTS_NPZ.exists():
        d = np.load(LATENTS_NPZ)
        print(f"[cached] Loaded {len(d['latents']):,} nearby 32x32x4 latents from {LATENTS_NPZ}", flush=True)
        return d["latents"], d["cond_raw"], ok_df

    # Filter out missing-green-band purple DR10 tiles and bogus Re>45" outliers
    clean_rows = []
    for row in ok_df.itertuples(index=False):
        if row.re_arcsec > 45.0:
            continue
        arr = np.asarray(Image.open(IMG_DIR / f"{row.objid}.png").convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        bright = lum > 0.12
        if int(bright.sum()) < 800:  # Reject tiny or empty objects
            continue
        rm, gm, bm = float(arr[:, :, 0][bright].mean()), float(arr[:, :, 1][bright].mean()), float(arr[:, :, 2][bright].mean())
        if rm > 1.25 * gm and bm > 1.25 * gm:  # Missing g/r band -> purple artifact
            continue
        clean_rows.append(row._asdict())
    ok_df = pd.DataFrame(clean_rows).reset_index(drop=True)
    ok_df.to_parquet(DATA_DIR / "sdss_nearby_clean.parquet", index=False)
    print(f"Color & size verified: {len(ok_df):,} ultra-crisp nearby galaxies (removed purple/missing-band tiles)", flush=True)

    print(
        f"Pre-encoding {len(ok_df):,} ultra-nearby 256x256 galaxies "
        f"(8x views for Re>=10.5\", 4x views for 7.5\"<=Re<10.5\") in FP16 on {device}...",
        flush=True,
    )
    vae_enc = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16).to(device).eval()
    lat_chunks, cond_chunks, batch_imgs, batch_conds = [], [], [], []
    t0 = time.time()

    def flush():
        if not batch_imgs:
            return
        x = torch.from_numpy(np.stack(batch_imgs, axis=0)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        x = x.to(device=device, dtype=torch.float16)
        with torch.no_grad():
            z = vae_enc.encode(x).latent_dist.mean * VAE_SCALE
        lat_chunks.append(z.cpu().numpy().astype(np.float16))
        cond_chunks.append(np.stack(batch_conds, axis=0).astype(np.float32))
        batch_imgs.clear()
        batch_conds.clear()

    for idx, row in enumerate(ok_df.itertuples(index=False)):
        arr = np.asarray(Image.open(IMG_DIR / f"{row.objid}.png").convert("RGB"), dtype=np.uint8)
        c = np.array([row.log_mstar, row.log_sfr, row.log_ssfr, row.ba], dtype=np.float32)
        if row.re_arcsec >= 10.5:
            # Full 8-fold dihedral symmetry for the largest, sharpest NGC/UGC-scale galaxies!
            fl = np.fliplr(arr).copy()
            views = [
                arr,
                np.rot90(arr, 1).copy(),
                np.rot90(arr, 2).copy(),
                np.rot90(arr, 3).copy(),
                fl,
                np.rot90(fl, 1).copy(),
                np.rot90(fl, 2).copy(),
                np.rot90(fl, 3).copy(),
            ]
        else:
            views = [arr, np.rot90(arr, 1).copy(), np.rot90(arr, 2).copy(), np.fliplr(arr).copy()]
        for v in views:
            batch_imgs.append(v)
            batch_conds.append(c)
            if len(batch_imgs) >= 32:
                flush()
        if (idx + 1) % 300 == 0 or (idx + 1) == len(ok_df):
            print(f"  Encoded {idx+1}/{len(ok_df)} galaxies ({time.time()-t0:.1f}s)", flush=True)
    flush()

    del vae_enc
    if device.type == "mps":
        torch.mps.empty_cache()

    latents = np.concatenate(lat_chunks, axis=0)
    cond_raw = np.concatenate(cond_chunks, axis=0)
    np.savez_compressed(LATENTS_NPZ, latents=latents, cond_raw=cond_raw)
    print(f"Saved {len(latents):,} nearby latents ({latents.nbytes/1e6:.1f} MB) -> {LATENTS_NPZ}", flush=True)
    return latents, cond_raw, ok_df


@torch.no_grad()
def decode_latents(vae: AutoencoderKL, z: torch.Tensor, batch_size: int = 8) -> np.ndarray:
    imgs = []
    for i in range(0, len(z), batch_size):
        zb = z[i : i + batch_size]
        x = vae.decode(zb / VAE_SCALE).sample
        x = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()
        imgs.append(np.transpose(x, (0, 2, 3, 1)))
    return np.concatenate(imgs, axis=0)


def save_verification_figures(
    ema_model: LatentFlowMatching256,
    vae: AutoencoderKL,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    ok_df: pd.DataFrame,
    device: torch.device,
    tag: str = "",
) -> None:
    # 1. 5x5 Face-on Conditioning Grid across MPA-JHU total (M*, SFR)
    mstars = [9.2, 9.7, 10.2, 10.6, 11.0]
    sfrs = [-1.8, -1.0, -0.3, +0.3, +0.9]
    conds = [[ms, sf, sf - ms, 0.82] for ms in reversed(mstars) for sf in sfrs]
    c_norm = (np.array(conds, dtype=np.float32) - cond_mean) / cond_std
    z = ema_model.sample_latents(torch.tensor(c_norm, device=device), n_steps=50, cfg_scale=2.4, seed=42)
    imgs = decode_latents(vae, z)

    fig, axes = plt.subplots(5, 5, figsize=(10.5, 10.5), facecolor="black")
    for idx, ax in enumerate(axes.flat):
        r, col = divmod(idx, 5)
        ax.imshow(np.clip(imgs[idx], 0, 1))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e1e1e")
        if r == 4:
            ax.set_xlabel(f"{sfrs[col]:+.1f}", color="white", fontsize=9.5)
        if col == 0:
            ax.set_ylabel(f"{list(reversed(mstars))[r]:.1f}", color="white", fontsize=9.5)
    fig.suptitle(
        "Ultra-Nearby SDSS+DR10 256×256 Latent Flow ($b/a=0.82$): $\\log_{10}(M_*/M_\\odot)$ vs $\\log_{10}(\\mathrm{SFR})$",
        color="white",
        fontsize=10.8,
        y=0.98,
    )
    fig.supxlabel(r"Total $\log_{10}(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", color="white", fontsize=11, y=0.02)
    fig.supylabel(r"$\log_{10}(M_*\,/\,M_\odot)$", color="white", fontsize=11, x=0.02)
    plt.tight_layout(rect=[0.04, 0.04, 0.99, 0.95])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"fig_diffusion_grid_mstar_sfr{tag}"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, facecolor="black")
    if tag == "":
        fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="black")
    plt.close(fig)
    print(f"Saved grid -> {FIG_DIR / (stem + '.png')}", flush=True)

    if tag != "":
        return

    # 2. Direct Real vs Generated 256x256 Side-by-Side Comparison
    targets = [
        (10.8, -1.5, 0.78, "Massive Quenched"),
        (10.6, +0.2, 0.45, "Massive Tilted Spiral"),
        (10.6, +0.6, 0.84, "Massive Grand Spiral"),
        (10.2, -0.3, 0.78, "Mid-Mass Barred Spiral"),
        (10.2, +0.5, 0.84, "Mid-Mass Blue Spiral"),
        (9.7, -0.3, 0.42, "Low-Mass Tilted Disk"),
        (9.6, +0.1, 0.82, "Blue Face-on Spiral"),
        (9.1, -0.4, 0.80, "Blue Dwarf"),
    ]
    lm = ok_df["log_mstar"].to_numpy()
    lsfr = ok_df["log_sfr"].to_numpy()
    lssfr = ok_df["log_ssfr"].to_numpy()
    ba = ok_df["ba"].to_numpy()
    re = ok_df["re_arcsec"].to_numpy()

    picked = []
    for tm, ts, tb, _ in targets:
        dist = ((lm - tm) / 0.30) ** 2 + ((lsfr - ts) / 0.40) ** 2 + ((ba - tb) / 0.14) ** 2 - 0.04 * np.clip(re, 7.5, 25.0)
        picked.append(int(np.argmin(dist)))

    c_sel = np.stack([lm[picked], lsfr[picked], lssfr[picked], ba[picked]], axis=1).astype(np.float32)
    c_rep = (np.repeat(c_sel, 3, axis=0) - cond_mean) / cond_std
    z_gen = ema_model.sample_latents(torch.tensor(c_rep, device=device), n_steps=50, cfg_scale=2.3, seed=123)
    g_imgs = decode_latents(vae, z_gen).reshape(8, 3, 256, 256, 3)

    def sharp(im):
        gr = 0.299 * im[36:220, 36:220, 0] + 0.587 * im[36:220, 36:220, 1] + 0.114 * im[36:220, 36:220, 2]
        return float(np.mean(laplace(gr) ** 2))

    r_sh, g_sh = [], []
    fig, axes = plt.subplots(8, 4, figsize=(8.8, 17.0), facecolor="black")
    for r, idx in enumerate(picked):
        r_im = np.asarray(Image.open(IMG_DIR / f"{ok_df.at[idx,'objid']}.png").convert("RGB"), dtype=np.float32) / 255.0
        r_sh.append(sharp(r_im))
        axes[r, 0].imshow(r_im)
        axes[r, 0].set_ylabel(
            f"{targets[r][3]}\n$M_*={lm[idx]:.2f}$\nSFR$={lsfr[idx]:+.2f}$\n$b/a={ba[idx]:.2f}$",
            color="white",
            fontsize=8.0,
        )
        if r == 0:
            axes[r, 0].set_title("REAL SDSS+DR10 (256×256)", color="#60a5fa", fontsize=9.0, pad=6)
        for c in range(3):
            g_im = np.clip(g_imgs[r, c], 0, 1)
            g_sh.append(sharp(g_im))
            axes[r, c + 1].imshow(g_im)
            if r == 0:
                axes[r, c + 1].set_title(f"Generated #{c+1}", color="#4ade80", fontsize=9.5, pad=6)
        for col in range(4):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_edgecolor("#222222")

    fig.suptitle(
        f"Ultra-Nearby SDSS+DR10 256×256 Latent Flow: Real vs Generated at Identical $(M_*, \\mathrm{{SFR}}, b/a)$\n"
        f"Laplacian Sharpness: Real={np.mean(r_sh):.5f} vs Gen={np.mean(g_sh):.5f} (Ratio={np.mean(g_sh)/np.mean(r_sh):.2f})",
        color="white",
        fontsize=10.5,
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig_real_vs_generated_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Nearby 256x256 Sharpness: Real={np.mean(r_sh):.6f} | Gen={np.mean(g_sh):.6f} | Ratio={np.mean(g_sh)/np.mean(r_sh):.3f}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    latents_f16, cond_raw, ok_df = encode_nearby_latents(device)
    cond_mean = cond_raw.mean(axis=0)
    cond_std = np.maximum(cond_raw.std(axis=0), 1e-4)
    cond_norm = (cond_raw - cond_mean) / cond_std

    ds = TensorDataset(
        torch.from_numpy(latents_f16.astype(np.float32)),
        torch.from_numpy(cond_norm.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    base_dim = 96
    unet = LatentUNet32(latent_ch=4, cond_in_dim=4, base_dim=base_dim)
    model = LatentFlowMatching256(unet).to(device)
    if INIT_CKPT.exists():
        ck = torch.load(INIT_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(ck["ema_state"])
        print(f"Warm-started from {INIT_CKPT.name}", flush=True)
    ema_model = copy.deepcopy(model).eval()
    vae_dec = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    use_bf16 = device.type == "mps"
    print(
        f"\nTraining Ultra-Nearby SDSS+DR10 256x256 Latent Flow on {device} (bf16={use_bf16}) | "
        f"N_views={len(ds):,} | epochs={args.epochs} ({len(loader)} steps/ep, total {len(loader)*args.epochs:,} steps)",
        flush=True,
    )
    t0 = time.time()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for z, c in loader:
            z, c = z.to(device), c.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model.training_loss(z, c, p_uncond=0.12)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            decay = min(0.996, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)
            losses.append(float(loss.item()))
        sched.step()

        if ep in (1, 5, 10) or ep % 10 == 0 or ep == args.epochs:
            print(f"  ep {ep:03d}/{args.epochs} (step {step}) | loss={np.mean(losses):.4f} | {(time.time()-t0)/60:.1f} min", flush=True)
        if ep == 25 and ep < args.epochs:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": base_dim},
                OUT_CKPT,
            )
            save_verification_figures(ema_model, vae_dec, cond_mean, cond_std, ok_df, device, tag="_nearby_ep25")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": base_dim},
        OUT_CKPT,
    )
    print(f"Saved ultra-nearby checkpoint -> {OUT_CKPT}", flush=True)
    save_verification_figures(ema_model, vae_dec, cond_mean, cond_std, ok_df, device, tag="")


if __name__ == "__main__":
    main()
