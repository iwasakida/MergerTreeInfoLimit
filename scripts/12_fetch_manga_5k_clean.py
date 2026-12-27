#!/usr/bin/env python3
"""Fetch 5,500+ crisp, bright, well-resolved MaNGA DR17 128x128 RGB cutouts (polite rate limiting)
and produce clean black-sky paired 64x64 + 128x128 datasets for cascaded Conditional Flow Matching."""

from __future__ import annotations

import concurrent.futures
import io
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OLD_IMG_DIR = ROOT / "data" / "derived" / "manga_diffusion_128" / "images"
OUT_DIR = ROOT / "data" / "derived" / "manga_cascaded_5k"
IMG_DIR = OUT_DIR / "images"
FIG_DIR = ROOT / "figures"

DRPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/drpall-v3_1_1.fits")
DAPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/dapall-v3_1_1-3.1.0.fits")

IMG_SIZE = 128
TARGET_N = 5500
THREAD_LOCAL = threading.local()
RATE_LOCK = threading.Lock()
LAST_REQ = [0.0]


def polite_wait(min_interval: float = 0.14) -> None:
    with RATE_LOCK:
        now = time.time()
        dt = now - LAST_REQ[0]
        if dt < min_interval:
            time.sleep(min_interval - dt)
        LAST_REQ[0] = time.time()


def get_session() -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "MergerTreeInfoLimit/0.3 (academic research)"})
        THREAD_LOCAL.session = sess
    return sess


def build_catalog() -> pd.DataFrame:
    from astropy.io import fits

    with fits.open(DRPALL) as h1:
        d1 = h1[1].data
        df1 = pd.DataFrame(
            {
                "plateifu": [str(s).strip() for s in d1["plateifu"]],
                "ra": d1["objra"].astype(np.float64),
                "dec": d1["objdec"].astype(np.float64),
                "z": d1["nsa_z"].astype(np.float64),
                "mstar_h2": d1["nsa_elpetro_mass"].astype(np.float64),
                "re_arcsec": d1["nsa_elpetro_th50_r"].astype(np.float64),
            }
        )
    with fits.open(DAPALL) as h2:
        d2 = h2[1].data
        df2 = pd.DataFrame(
            {
                "plateifu": [str(s).strip() for s in d2["PLATEIFU"]],
                "sfr": d2["SFR_TOT"].astype(np.float64),
            }
        ).drop_duplicates(subset=["plateifu"])

    m = df1.merge(df2, on="plateifu")
    m["mstar_msun"] = m["mstar_h2"] / 0.49
    valid = (
        (m["mstar_msun"] >= 10**8.8)
        & (m["mstar_msun"] <= 10**11.8)
        & (m["z"] > 0.008)
        & (m["z"] < 0.065)
        & (m["re_arcsec"] >= 3.5)
        & (m["re_arcsec"] <= 28.0)
        & (m["sfr"] >= 0.0)
        & np.isfinite(m["ra"])
        & np.isfinite(m["dec"])
    )
    v = m[valid].copy().reset_index(drop=True)
    v["log_mstar"] = np.log10(v["mstar_msun"])
    v["log_sfr"] = np.log10(np.maximum(v["sfr"], 1e-4))
    v["log_ssfr"] = v["log_sfr"] - v["log_mstar"]
    # Tighter, cleaner FOV (~6.8 * Re) so spiral arms & disks fill the frame crisply
    v["pixscale"] = np.clip(6.8 * v["re_arcsec"] / IMG_SIZE, 0.262, 0.72)

    # Prioritize larger angular size (more resolved spiral arms!) while stratifying across (M*, SFR)
    v["_mb"] = pd.qcut(v["log_mstar"], q=5, labels=False, duplicates="drop")
    v["_sb"] = pd.qcut(v["log_sfr"], q=5, labels=False, duplicates="drop")
    groups = v.groupby(["_mb", "_sb"])
    per_cell = max(1, TARGET_N // len(groups))
    picked = []
    for _, g in groups:
        # Sort by re_arcsec descending so we prefer well-resolved nearby galaxies
        g_sorted = g.sort_values("re_arcsec", ascending=False)
        picked.append(g_sorted.head(min(len(g_sorted), per_cell)))
    sel = pd.concat(picked, ignore_index=True)
    if len(sel) < TARGET_N:
        rem = v[~v["plateifu"].isin(set(sel["plateifu"]))].sort_values("re_arcsec", ascending=False)
        sel = pd.concat([sel, rem.head(TARGET_N - len(sel))], ignore_index=True)
    return sel.drop(columns=["_mb", "_sb"]).reset_index(drop=True)


def quality_check(arr: np.ndarray) -> bool:
    h, w, _ = arr.shape
    c = arr[h // 2 - 16 : h // 2 + 16, w // 2 - 16 : w // 2 + 16]
    border = np.concatenate(
        [arr[:12, :, :].reshape(-1, 3), arr[-12:, :, :].reshape(-1, 3), arr[:, :12, :].reshape(-1, 3), arr[:, -12:, :].reshape(-1, 3)],
        axis=0,
    )
    c_lum = float(c.mean())
    b_med = float(np.median(border))
    b_std = float(np.std(border))
    if c_lum < b_med + 12.0:
        return False
    if b_med > 38.0 or b_std > 32.0:
        return False
    return True


def clean_dark_sky(arr_u8: np.ndarray) -> np.ndarray:
    """Gently subtract residual gray sky floor & softly vignette outer corners so training images
    have clean black cosmic sky while preserving 100% of faint outer spiral arms."""
    arr = arr_u8.astype(np.float32) / 255.0
    border = np.concatenate(
        [arr[:10, :, :].reshape(-1, 3), arr[-10:, :, :].reshape(-1, 3), arr[:, :10, :].reshape(-1, 3), arr[:, -10:, :].reshape(-1, 3)],
        axis=0,
    )
    sky = np.percentile(border, 55, axis=0).reshape(1, 1, 3)
    out = np.clip((arr - sky) / np.maximum(1.0 - sky, 0.35), 0.0, 1.0)
    # Very gentle corner vignette (only beyond r > 0.78) to suppress unrelated corner background stars
    h, w, _ = out.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.sqrt(((xx - cx) / (w / 2.0)) ** 2 + ((yy - cy) / (h / 2.0)) ** 2)
    vig = np.clip(1.0 - np.clip((r - 0.78) / 0.30, 0.0, 1.0) ** 2, 0.0, 1.0)
    out = out * vig[:, :, None]
    return (out * 255.0).round().astype(np.uint8)


def fetch_one(row) -> tuple[str, str]:
    pid = row.plateifu
    dest = IMG_DIR / f"{pid}.png"
    if dest.exists() and dest.stat().st_size > 500:
        return pid, "cached"

    # Reuse already-downloaded crisp 128x128 cutout from previous run if available!
    old = OLD_IMG_DIR / f"{pid}.png"
    if old.exists() and old.stat().st_size > 500:
        arr = np.asarray(Image.open(old).convert("RGB"), dtype=np.float32)
        if quality_check(arr):
            Image.open(old).convert("RGB").save(dest)
            return pid, "reused"

    url = (
        f"https://www.legacysurvey.org/viewer/jpeg-cutout"
        f"?ra={row.ra:.6f}&dec={row.dec:.6f}&size={IMG_SIZE}&pixscale={row.pixscale:.3f}&layer=ls-dr9"
    )
    sess = get_session()
    for attempt in range(4):
        try:
            polite_wait(0.14)
            r = sess.get(url, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            if img.size != (IMG_SIZE, IMG_SIZE):
                img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
            arr = np.asarray(img, dtype=np.float32)
            if not quality_check(arr):
                return pid, "low_quality"
            img.save(dest)
            return pid, "ok"
        except Exception as exc:
            if attempt == 3:
                return pid, f"err:{type(exc).__name__}"
            time.sleep(2.0 * (attempt + 1))
    return pid, "err:retry"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    sel = pd.read_parquet(OUT_DIR / "manga_5k_sample.parquet")
    print(f"Fetching/reusing up to {len(sel)} well-resolved MaNGA 128x128 galaxies (polite 6 workers)...", flush=True)

    t0 = time.time()
    statuses = {}
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_one, r) for r in sel.itertuples(index=False)]
        for fut in concurrent.futures.as_completed(futs):
            pid, st = fut.result()
            statuses[pid] = st
            done += 1
            if done % 250 == 0 or done == len(sel):
                rate = done / max(time.time() - t0, 1e-3)
                print(f"  Progress {done}/{len(sel)} ({rate:.1f}/s)", flush=True)

    sel["img_status"] = sel["plateifu"].map(statuses)
    ok_df = sel[sel["img_status"].isin(["ok", "cached", "reused"])].reset_index(drop=True)
    ok_df.to_parquet(OUT_DIR / "manga_5k_ok.parquet", index=False)

    imgs_128 = []
    imgs_64 = []
    for pid in ok_df["plateifu"]:
        raw = np.asarray(Image.open(IMG_DIR / f"{pid}.png").convert("RGB"), dtype=np.uint8)
        cleaned = clean_dark_sky(raw)
        imgs_128.append(cleaned)
        im64 = np.asarray(Image.fromarray(cleaned).resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
        imgs_64.append(im64)

    arr128 = np.stack(imgs_128, axis=0)
    arr64 = np.stack(imgs_64, axis=0)

    np.savez_compressed(
        OUT_DIR / "manga_clean_5k.npz",
        images_128=arr128,
        images_64=arr64,
        log_mstar=ok_df["log_mstar"].to_numpy(dtype=np.float32),
        log_sfr=ok_df["log_sfr"].to_numpy(dtype=np.float32),
        log_ssfr=ok_df["log_ssfr"].to_numpy(dtype=np.float32),
        plateifu=ok_df["plateifu"].to_numpy(),
    )

    # Preview 24 cleaned dark-sky training galaxies
    fig, axes = plt.subplots(4, 6, figsize=(10.5, 7.0), facecolor="black")
    idxs = np.linspace(0, len(arr128) - 1, 24, dtype=int)
    for ax, i in zip(axes.flat, idxs):
        ax.imshow(arr128[i])
        ax.set_title(f"$M_*={ok_df.at[i,'log_mstar']:.1f}$, SFR$={ok_df.at[i,'log_sfr']:+.1f}$", color="white", fontsize=7.5, pad=2)
        ax.axis("off")
    fig.suptitle(f"Cleaned Dark-Sky Real MaNGA Training Samples (N={len(arr128):,})", color="white", fontsize=11)
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "preview_real_manga_5k_clean.png", dpi=160, facecolor="black")
    plt.close(fig)

    print("Status summary:", pd.Series(list(statuses.values())).value_counts().to_dict())
    print(f"Packed {len(arr128):,} clean dark-sky real galaxies (64x64 + 128x128) -> {OUT_DIR / 'manga_clean_5k.npz'}")


if __name__ == "__main__":
    main()
