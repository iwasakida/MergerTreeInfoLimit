#!/usr/bin/env python3
"""Fine-tune 256x256 Latent Flow Matching on tightly-framed, background-star-cleaned
high-angular-resolution MaNGA galaxies (Re >= 6.8") so every galaxy fills ~75% of the
256x256 frame (24x24 SD-VAE latent pixels instead of 6-10) with zero stray dots."""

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
from scipy.ndimage import binary_dilation, gaussian_filter, label, laplace
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.latent_flow_256 import LatentFlowMatching256, LatentUNet32, VAE_SCALE

RAW_DIR = ROOT / "data" / "derived" / "manga_latent_256"
RAW_IMG_DIR = RAW_DIR / "images"
CRISP_DIR = ROOT / "data" / "derived" / "manga_crisp_256"
CRISP_IMG_DIR = CRISP_DIR / "images"
LATENTS_NPZ = CRISP_DIR / "manga_crisp_256_latents_4x.npz"
MODELS_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "figures"
BASE_CKPT = MODELS_DIR / "latent_flow_256.pt"
CRISP_CKPT = MODELS_DIR / "latent_flow_256_crisp.pt"


def tight_clean_256(img_u8: np.ndarray, re_arcsec: float, pixscale: float) -> tuple[np.ndarray, bool]:
    """Tightly frame central galaxy (~4.5*Re -> ~75% of 256x256) and mask out stray background stars."""
    arr = img_u8.astype(np.float32) / 255.0
    h, w, _ = arr.shape
    cy, cx = h // 2, w // 2

    # 1. Connected-component central galaxy isolation (removes stray foreground stars & distant companions)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mask = gaussian_filter(lum, sigma=1.3) > 0.030
    lbl, _ = label(mask)
    center_lbls = set(np.unique(lbl[cy - 14 : cy + 14, cx - 14 : cx + 14])) - {0}
    if not center_lbls:
        return img_u8, False

    keep = np.isin(lbl, list(center_lbls))
    # Reject saturated foreground-star blobs (bright clipped magenta/white spots detached or dominating)
    keep_dil = binary_dilation(keep, iterations=9)
    soft_keep = np.clip(gaussian_filter(keep_dil.astype(np.float32), sigma=4.0) * 1.18, 0.0, 1.0)
    arr = arr * soft_keep[:, :, None]

    # 2. Tight crop around 4.5 * Re so spiral arms & dust lanes fill 75-80% of 256x256
    fov_arcsec = 256.0 * pixscale
    target_fov = float(np.clip(4.5 * re_arcsec, 24.0, fov_arcsec))
    crop_px = int(round(256.0 * target_fov / fov_arcsec))
    crop_px = max(120, min(256, crop_px))
    s = (256 - crop_px) // 2
    crop = arr[s : s + crop_px, s : s + crop_px]

    # Check quality: reject clipped bright stars or empty crops
    c_lum = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    if float(c_lum.max()) < 0.22:
        return img_u8, False
    # Reject saturated magenta foreground-star artifacts (R>0.92, B>0.92, G<0.35)
    magenta_frac = float(np.mean((crop[:, :, 0] > 0.90) & (crop[:, :, 2] > 0.90) & (crop[:, :, 1] < 0.35)))
    if magenta_frac > 0.0005:
        return img_u8, False

    im = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    if crop_px < 256:
        im = im.resize((256, 256), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8), True


def build_crisp_dataset() -> pd.DataFrame:
    CRISP_IMG_DIR.mkdir(parents=True, exist_ok=True)
    ok_pq = CRISP_DIR / "manga_crisp_256_ok.parquet"
    if ok_pq.exists():
        df = pd.read_parquet(ok_pq)
        print(f"[cached] {len(df):,} crisp tightly-framed 256x256 galaxies in {CRISP_IMG_DIR}", flush=True)
        return df

    raw_df = pd.read_parquet(RAW_DIR / "manga_256_ok.parquet")
    # Select well-resolved nearby galaxies (Re >= 6.8") where spiral arms & dust lanes are clearly resolved
    sub = raw_df[raw_df["re_arcsec"] >= 6.8].sort_values("re_arcsec", ascending=False).reset_index(drop=True)
    print(f"Building tightly-framed star-cleaned 256x256 dataset from {len(sub):,} nearby MaNGA galaxies (Re >= 6.8\")...", flush=True)

    kept_rows = []
    for row in sub.itertuples(index=False):
        src = RAW_IMG_DIR / f"{row.plateifu}.png"
        if not src.exists():
            continue
        raw = np.asarray(Image.open(src).convert("RGB"), dtype=np.uint8)
        cln, ok = tight_clean_256(raw, float(row.re_arcsec), float(row.pixscale))
        if ok:
            Image.fromarray(cln).save(CRISP_IMG_DIR / f"{row.plateifu}.png")
            kept_rows.append(row._asdict())

    crisp_df = pd.DataFrame(kept_rows).reset_index(drop=True)
    crisp_df.to_parquet(ok_pq, index=False)
    print(f"Saved {len(crisp_df):,} crisp star-cleaned 256x256 galaxies -> {ok_pq}", flush=True)
    return crisp_df


def encode_crisp_latents(crisp_df: pd.DataFrame, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    if LATENTS_NPZ.exists():
        d = np.load(LATENTS_NPZ)
        print(f"[cached] Loaded {len(d['latents']):,} crisp 32x32x4 latents from {LATENTS_NPZ}", flush=True)
        return d["latents"], d["cond_raw"]

    print(f"Pre-encoding {len(crisp_df):,} crisp 256x256 galaxies × 4 views (FP16 bs=32) on {device}...", flush=True)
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

    for idx, row in enumerate(crisp_df.itertuples(index=False)):
        arr = np.asarray(Image.open(CRISP_IMG_DIR / f"{row.plateifu}.png").convert("RGB"), dtype=np.uint8)
        c = np.array([row.log_mstar, row.log_sfr, row.log_ssfr, row.ba], dtype=np.float32)
        views = [arr, np.rot90(arr, 1).copy(), np.rot90(arr, 2).copy(), np.fliplr(arr).copy()]
        for v in views:
            batch_imgs.append(v)
            batch_conds.append(c)
            if len(batch_imgs) >= 32:
                flush()
        if (idx + 1) % 250 == 0 or (idx + 1) == len(crisp_df):
            print(f"  Encoded {idx+1}/{len(crisp_df)} galaxies ({time.time()-t0:.1f}s)", flush=True)
    flush()

    del vae_enc
    if device.type == "mps":
        torch.mps.empty_cache()

    latents = np.concatenate(lat_chunks, axis=0)
    cond_raw = np.concatenate(cond_chunks, axis=0)
    np.savez_compressed(LATENTS_NPZ, latents=latents, cond_raw=cond_raw)
    print(f"Saved {len(latents):,} crisp latents ({latents.nbytes/1e6:.1f} MB) -> {LATENTS_NPZ}", flush=True)
    return latents, cond_raw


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
    crisp_df: pd.DataFrame,
    device: torch.device,
) -> None:
    # 1. 5x5 Face-on Conditioning Grid
    mstars = [9.3, 9.8, 10.3, 10.7, 11.1]
    sfrs = [-2.2, -1.5, -1.0, -0.5, -0.1]
    conds = [[ms, sf, sf - ms, 0.80] for ms in reversed(mstars) for sf in sfrs]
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
        "Crisp 256×256 Latent Flow Matching ($b/a=0.80$, Tight-Framed): $\\log_{10}(M_*/M_\\odot)$ vs $\\log_{10}(\\mathrm{SFR})$",
        color="white",
        fontsize=11.0,
        y=0.98,
    )
    fig.supxlabel(r"MaNGA $\log_{10}(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", color="white", fontsize=11, y=0.02)
    fig.supylabel(r"$\log_{10}(M_*\,/\,M_\odot)$", color="white", fontsize=11, x=0.02)
    plt.tight_layout(rect=[0.04, 0.04, 0.99, 0.95])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.png", dpi=220, facecolor="black")
    fig.savefig(FIG_DIR / "fig_diffusion_grid_mstar_sfr.pdf", facecolor="black")
    plt.close(fig)

    # 2. Direct Real vs Generated 256x256 Comparison
    targets = [
        (10.8, -2.0, 0.78, "Massive Quenched"),
        (10.7, -0.9, 0.45, "Massive Tilted Disk"),
        (10.6, -0.3, 0.82, "Massive Face-on Spiral"),
        (10.3, -1.2, 0.78, "Mid-Mass Barred Spiral"),
        (10.2, -0.4, 0.84, "Mid-Mass Blue Spiral"),
        (9.8, -1.0, 0.40, "Low-Mass Tilted Disk"),
        (9.7, -0.4, 0.80, "Blue Face-on Spiral"),
        (9.3, -0.8, 0.78, "Blue Dwarf"),
    ]
    lm = crisp_df["log_mstar"].to_numpy()
    lsfr = crisp_df["log_sfr"].to_numpy()
    lssfr = crisp_df["log_ssfr"].to_numpy()
    ba = crisp_df["ba"].to_numpy()

    picked = []
    for tm, ts, tb, _ in targets:
        dist = ((lm - tm) / 0.35) ** 2 + ((lsfr - ts) / 0.45) ** 2 + ((ba - tb) / 0.15) ** 2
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
        r_im = np.asarray(Image.open(CRISP_IMG_DIR / f"{crisp_df.at[idx,'plateifu']}.png").convert("RGB"), dtype=np.float32) / 255.0
        r_sh.append(sharp(r_im))
        axes[r, 0].imshow(r_im)
        axes[r, 0].set_ylabel(
            f"{targets[r][3]}\n$M_*={lm[idx]:.2f}$\nSFR$={lsfr[idx]:+.2f}$\n$b/a={ba[idx]:.2f}$",
            color="white",
            fontsize=8.0,
        )
        if r == 0:
            axes[r, 0].set_title("REAL MaNGA (Tight 256×256)", color="#60a5fa", fontsize=9.0, pad=6)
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
        f"Crisp Tight-Framed 256×256 Latent Flow: Real vs Generated at Identical $(M_*, \\mathrm{{SFR}}, b/a)$\n"
        f"Laplacian Sharpness: Real={np.mean(r_sh):.5f} vs Gen={np.mean(g_sh):.5f} (Ratio={np.mean(g_sh)/np.mean(r_sh):.2f})",
        color="white",
        fontsize=10.5,
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "fig_real_vs_generated_256.png", dpi=180, facecolor="black")
    plt.close(fig)
    print(f"Crisp 256x256 Sharpness: Real={np.mean(r_sh):.6f} | Gen={np.mean(g_sh):.6f} | Ratio={np.mean(g_sh)/np.mean(r_sh):.3f}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    crisp_df = build_crisp_dataset()
    latents_f16, cond_raw = encode_crisp_latents(crisp_df, device)

    # Keep exact normalization from base checkpoint so fine-tuning starts seamlessly!
    base_ck = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cond_mean = base_ck["cond_mean"]
    cond_std = base_ck["cond_std"]
    base_dim = int(base_ck["base_dim"])
    cond_norm = (cond_raw - cond_mean) / cond_std

    ds = TensorDataset(
        torch.from_numpy(latents_f16.astype(np.float32)),
        torch.from_numpy(cond_norm.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    unet = LatentUNet32(latent_ch=4, cond_in_dim=4, base_dim=base_dim)
    model = LatentFlowMatching256(unet).to(device)
    model.load_state_dict(base_ck["ema_state"])
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    use_bf16 = device.type == "mps"
    print(
        f"\nFine-tuning 256x256 Latent Flow Matching from {BASE_CKPT.name} on {len(ds):,} tight star-free views | "
        f"epochs={args.epochs} ({len(loader)} steps/ep, total {len(loader)*args.epochs:,} steps)",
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
            decay = min(0.995, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)
            losses.append(float(loss.item()))
        sched.step()
        if ep in (1, 5, 10) or ep % 10 == 0 or ep == args.epochs:
            print(f"  ep {ep:03d}/{args.epochs} (step {step}) | loss={np.mean(losses):.4f} | {(time.time()-t0)/60:.1f} min", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"ema_state": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "cond_mean": cond_mean, "cond_std": cond_std, "base_dim": base_dim},
        CRISP_CKPT,
    )
    print(f"Saved crisp checkpoint -> {CRISP_CKPT}", flush=True)

    vae_dec = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()
    save_verification_figures(ema_model, vae_dec, cond_mean, cond_std, crisp_df, device)


if __name__ == "__main__":
    main()
