#!/usr/bin/env python3
"""Fetch 3,500 high-SNR, bright, nearby MaNGA DR17 128x128 RGB cutouts from Legacy Surveys DR9."""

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
DIFF_DIR = ROOT / "data" / "derived" / "manga_diffusion_128"
IMG_DIR = DIFF_DIR / "images"
FIG_DIR = ROOT / "figures"

DRPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/drpall-v3_1_1.fits")
DAPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/dapall-v3_1_1-3.1.0.fits")

TARGET_N = 5000
IMG_SIZE = 128
THREAD_LOCAL = threading.local()


def get_session() -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "MergerTreeInfoLimit/0.2 (research)"})
        THREAD_LOCAL.session = sess
    return sess


def build_hq_manga_catalog() -> pd.DataFrame:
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
                "ba": d1["nsa_elpetro_ba"].astype(np.float64),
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
    # Strict quality selection: nearby, well-resolved, clean angular size so cutouts are crisp & high-SNR
    valid = (
        (m["mstar_msun"] >= 10**8.8)
        & (m["mstar_msun"] <= 10**11.8)
        & (m["z"] > 0.008)
        & (m["z"] < 0.060)
        & (m["re_arcsec"] >= 3.5)
        & (m["re_arcsec"] <= 25.0)
        & (m["sfr"] >= 0.0)
        & np.isfinite(m["ra"])
        & np.isfinite(m["dec"])
    )
    v = m[valid].copy().reset_index(drop=True)
    v["log_mstar"] = np.log10(v["mstar_msun"])
    v["log_sfr"] = np.log10(np.maximum(v["sfr"], 1e-4))
    v["log_ssfr"] = v["log_sfr"] - v["log_mstar"]

    # Adaptive pixscale at native Legacy Surveys resolution (0.262"/pix floor -> never oversample noise!)
    # Target FOV = 128 * pixscale ~ 7.5 * re_arcsec so galaxy sits cleanly centered with dark sky margin
    v["pixscale"] = np.clip(7.5 * v["re_arcsec"] / IMG_SIZE, 0.262, 0.75)

    # 2D stratified sample across (log_mstar x log_sfr) 5x5 grid
    v["_mb"] = pd.qcut(v["log_mstar"], q=5, labels=False, duplicates="drop")
    v["_sb"] = pd.qcut(v["log_sfr"], q=5, labels=False, duplicates="drop")
    groups = v.groupby(["_mb", "_sb"])
    per_cell = max(1, TARGET_N // len(groups))
    picked = [g.sample(n=min(len(g), per_cell), random_state=42) for _, g in groups]
    sel = pd.concat(picked, ignore_index=True)
    if len(sel) < TARGET_N:
        rem = v[~v["plateifu"].isin(set(sel["plateifu"]))]
        sel = pd.concat([sel, rem.sample(n=min(len(rem), TARGET_N - len(sel)), random_state=42)], ignore_index=True)
    return sel.drop(columns=["_mb", "_sb"]).reset_index(drop=True)


def quality_check_cutout(arr: np.ndarray) -> bool:
    """Reject noisy, blank, off-center, or bright-star-contaminated cutouts."""
    # Center 24x24 vs outer border 10px
    h, w, _ = arr.shape
    c = arr[h // 2 - 14 : h // 2 + 14, w // 2 - 14 : w // 2 + 14]
    border = np.concatenate(
        [arr[:10, :, :].reshape(-1, 3), arr[-10:, :, :].reshape(-1, 3), arr[:, :10, :].reshape(-1, 3), arr[:, -10:, :].reshape(-1, 3)],
        axis=0,
    )
    center_lum = float(c.mean())
    border_lum = float(np.median(border))
    border_std = float(np.std(border))
    # Must have a clear bright centered galaxy over a clean dark sky background
    if center_lum < border_lum + 18.0:
        return False
    if border_lum > 35.0 or border_std > 28.0:
        return False
    return True


def fetch_one(row) -> tuple[str, str]:
    pid = row.plateifu
    dest = IMG_DIR / f"{pid}.png"
    if dest.exists() and dest.stat().st_size > 500:
        return pid, "cached"

    url = (
        f"https://www.legacysurvey.org/viewer/jpeg-cutout"
        f"?ra={row.ra:.6f}&dec={row.dec:.6f}&size={IMG_SIZE}&pixscale={row.pixscale:.3f}&layer=ls-dr9"
    )
    sess = get_session()
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            if img.size != (IMG_SIZE, IMG_SIZE):
                img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
            arr = np.asarray(img, dtype=np.float32)
            if not quality_check_cutout(arr):
                return pid, "low_quality"
            img.save(dest)
            return pid, "ok"
        except Exception as exc:
            if attempt == 2:
                return pid, f"err:{type(exc).__name__}"
            time.sleep(1.5 * (attempt + 1))
    return pid, "err:retry"


def save_real_preview(imgs: np.ndarray, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(4, 6, figsize=(10, 6.8), facecolor="black")
    idxs = np.linspace(0, len(imgs) - 1, 24, dtype=int)
    for ax, i in zip(axes.flat, idxs):
        ax.imshow(imgs[i])
        ax.set_title(f"$M_*={df.at[i,'log_mstar']:.1f}$, SFR$={df.at[i,'log_sfr']:+.1f}$", color="white", fontsize=7.5, pad=2)
        ax.axis("off")
    fig.suptitle("Real MaNGA 128x128 High-SNR Training Samples (Legacy Surveys DR9)", color="white", fontsize=11)
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "preview_real_manga_128.png", dpi=160, facecolor="black")
    plt.close(fig)


def main() -> None:
    DIFF_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    cat_path = DIFF_DIR / "manga_hq_sample.parquet"
    sel = pd.read_parquet(cat_path)
    print(f"Fetching {len(sel)} high-SNR 128x128 MaNGA cutouts...")

    t0 = time.time()
    statuses = {}
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch_one, r) for r in sel.itertuples(index=False)]
        for fut in concurrent.futures.as_completed(futs):
            pid, st = fut.result()
            statuses[pid] = st
            done += 1
            if done % 250 == 0 or done == len(sel):
                rate = done / max(time.time() - t0, 1e-3)
                print(f"  Fetched {done}/{len(sel)} ({rate:.1f}/s)", flush=True)

    sel["img_status"] = sel["plateifu"].map(statuses)
    ok_df = sel[sel["img_status"].isin(["ok", "cached"])].reset_index(drop=True)
    ok_df.to_parquet(DIFF_DIR / "manga_hq_ok.parquet", index=False)

    imgs = np.stack(
        [np.asarray(Image.open(IMG_DIR / f"{pid}.png").convert("RGB"), dtype=np.uint8) for pid in ok_df["plateifu"]],
        axis=0,
    )
    np.savez_compressed(
        DIFF_DIR / "manga_dataset_128.npz",
        images=imgs,
        log_mstar=ok_df["log_mstar"].to_numpy(dtype=np.float32),
        log_sfr=ok_df["log_sfr"].to_numpy(dtype=np.float32),
        log_ssfr=ok_df["log_ssfr"].to_numpy(dtype=np.float32),
        plateifu=ok_df["plateifu"].to_numpy(),
    )
    save_real_preview(imgs, ok_df)
    print(f"Status summary: {pd.Series(list(statuses.values())).value_counts().to_dict()}")
    print(f"Packed {len(imgs)} crisp 128x128 real galaxies -> {DIFF_DIR / 'manga_dataset_128.npz'}")


if __name__ == "__main__":
    main()
