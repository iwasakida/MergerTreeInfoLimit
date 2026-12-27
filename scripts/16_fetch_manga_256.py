#!/usr/bin/env python3
"""Fetch up to 7,500 high-resolution 256x256 real MaNGA DR17 galaxies (Legacy Surveys DR9)
with (log M*, log SFR, log sSFR, axis_ratio b/a) for 256x256 Latent Flow Matching."""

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
OUT_DIR = ROOT / "data" / "derived" / "manga_latent_256"
IMG_DIR = OUT_DIR / "images"
FIG_DIR = ROOT / "figures"

DRPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/drpall-v3_1_1.fits")
DAPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/dapall-v3_1_1-3.1.0.fits")

IMG_SIZE = 256
TARGET_N = 7500
THREAD_LOCAL = threading.local()
RATE_LOCK = threading.Lock()
LAST_REQ = [0.0]


def polite_wait(min_interval: float = 0.13) -> None:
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
        sess.headers.update({"User-Agent": "MergerTreeInfoLimit/0.4 (academic research)"})
        THREAD_LOCAL.session = sess
    return sess


def build_catalog_256() -> pd.DataFrame:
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
    valid = (
        (m["mstar_msun"] >= 10**8.8)
        & (m["mstar_msun"] <= 10**11.8)
        & (m["z"] > 0.008)
        & (m["z"] < 0.070)
        & (m["re_arcsec"] >= 3.5)
        & (m["re_arcsec"] <= 35.0)
        & (m["ba"] >= 0.15)
        & (m["ba"] <= 1.0)
        & (m["sfr"] >= 0.0)
        & np.isfinite(m["ra"])
        & np.isfinite(m["dec"])
    )
    v = m[valid].copy().reset_index(drop=True)
    v["log_mstar"] = np.log10(v["mstar_msun"])
    v["log_sfr"] = np.log10(np.maximum(v["sfr"], 1e-4))
    v["log_ssfr"] = v["log_sfr"] - v["log_mstar"]
    # Native 0.262"/pix floor; FOV ~ 6.0 * Re so spiral arms fill ~75% of the 256x256 frame crisply!
    v["pixscale"] = np.clip(6.0 * v["re_arcsec"] / IMG_SIZE, 0.262, 0.45)

    # Sort by angular size (most resolved nearby galaxies first!)
    v = v.sort_values("re_arcsec", ascending=False).head(TARGET_N).reset_index(drop=True)
    return v


def quality_check_256(arr: np.ndarray) -> bool:
    h, w, _ = arr.shape
    c = arr[h // 2 - 28 : h // 2 + 28, w // 2 - 28 : w // 2 + 28]
    border = np.concatenate(
        [arr[:20, :, :].reshape(-1, 3), arr[-20:, :, :].reshape(-1, 3), arr[:, :20, :].reshape(-1, 3), arr[:, -20:, :].reshape(-1, 3)],
        axis=0,
    )
    c_lum = float(c.mean())
    b_med = float(np.median(border))
    b_std = float(np.std(border))
    if c_lum < b_med + 10.0:
        return False
    if b_med > 38.0 or b_std > 32.0:
        return False
    return True


def clean_dark_sky_256(arr_u8: np.ndarray) -> np.ndarray:
    arr = arr_u8.astype(np.float32) / 255.0
    border = np.concatenate(
        [arr[:18, :, :].reshape(-1, 3), arr[-18:, :, :].reshape(-1, 3), arr[:, :18, :].reshape(-1, 3), arr[:, -18:, :].reshape(-1, 3)],
        axis=0,
    )
    sky = np.percentile(border, 55, axis=0).reshape(1, 1, 3)
    out = np.clip((arr - sky) / np.maximum(1.0 - sky, 0.35), 0.0, 1.0)
    h, w, _ = out.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - (w - 1) / 2.0) / (w / 2.0)) ** 2 + ((yy - (h - 1) / 2.0) / (h / 2.0)) ** 2)
    vig = np.clip(1.0 - np.clip((r - 0.80) / 0.25, 0.0, 1.0) ** 2, 0.0, 1.0)
    out = out * vig[:, :, None]
    return (out * 255.0).round().astype(np.uint8)


def fetch_one(row) -> tuple[str, str]:
    pid = row.plateifu
    dest = IMG_DIR / f"{pid}.png"
    if dest.exists() and dest.stat().st_size > 1500:
        return pid, "cached"

    url = (
        f"https://www.legacysurvey.org/viewer/jpeg-cutout"
        f"?ra={row.ra:.6f}&dec={row.dec:.6f}&size={IMG_SIZE}&pixscale={row.pixscale:.3f}&layer=ls-dr9"
    )
    sess = get_session()
    for attempt in range(4):
        try:
            polite_wait(0.13)
            r = sess.get(url, timeout=35)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            if img.size != (IMG_SIZE, IMG_SIZE):
                img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
            arr = np.asarray(img, dtype=np.float32)
            if not quality_check_256(arr):
                return pid, "low_quality"
            cleaned = clean_dark_sky_256(arr.astype(np.uint8))
            Image.fromarray(cleaned).save(dest)
            return pid, "ok"
        except Exception as exc:
            if attempt == 3:
                return pid, f"err:{type(exc).__name__}"
            time.sleep(2.0 * (attempt + 1))
    return pid, "err:retry"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    sel = pd.read_parquet(OUT_DIR / "manga_256_sample.parquet")
    print(f"Fetching {len(sel):,} crisp 256x256 MaNGA galaxies (polite 6 workers)...", flush=True)

    t0 = time.time()
    statuses = {}
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_one, r) for r in sel.itertuples(index=False)]
        for fut in concurrent.futures.as_completed(futs):
            pid, st = fut.result()
            statuses[pid] = st
            done += 1
            if done % 300 == 0 or done == len(sel):
                rate = done / max(time.time() - t0, 1e-3)
                eta = (len(sel) - done) / max(rate, 1e-3)
                print(f"  Progress {done}/{len(sel)} ({rate:.1f}/s, ETA {eta/60:.1f} min)", flush=True)

    sel["img_status"] = sel["plateifu"].map(statuses)
    ok_df = sel[sel["img_status"].isin(["ok", "cached"])].reset_index(drop=True)
    ok_df.to_parquet(OUT_DIR / "manga_256_ok.parquet", index=False)

    # Preview 24 crisp 256x256 galaxies
    fig, axes = plt.subplots(4, 6, figsize=(11.5, 7.6), facecolor="black")
    idxs = np.linspace(0, len(ok_df) - 1, 24, dtype=int)
    for ax, i in zip(axes.flat, idxs):
        pid = ok_df.at[i, "plateifu"]
        ax.imshow(Image.open(IMG_DIR / f"{pid}.png"))
        ax.set_title(
            f"$M_*={ok_df.at[i,'log_mstar']:.1f}$, SFR$={ok_df.at[i,'log_sfr']:+.1f}$, $b/a={ok_df.at[i,'ba']:.2f}$",
            color="white",
            fontsize=6.8,
            pad=2,
        )
        ax.axis("off")
    fig.suptitle(f"256×256 High-Resolution Real MaNGA Training Samples (N={len(ok_df):,})", color="white", fontsize=11)
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "preview_real_manga_256.png", dpi=180, facecolor="black")
    plt.close(fig)

    print("Status summary:", pd.Series(list(statuses.values())).value_counts().to_dict())
    print(f"Ready: {len(ok_df):,} clean 256x256 galaxies in {IMG_DIR}")


if __name__ == "__main__":
    main()
