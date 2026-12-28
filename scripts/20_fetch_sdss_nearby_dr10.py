#!/usr/bin/env python3
"""Query 6,090 ultra-nearby, large-angular-size galaxies (Re >= 7.5", z <= 0.045) from SDSS DR17
with exact MPA-JHU (log M*, log SFR, b/a) and fetch crisp, tightly-framed, star-cleaned 256x256
Legacy Survey DR10/DR9 cutouts for high-resolution Latent Flow Matching."""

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
from scipy.ndimage import binary_dilation, gaussian_filter, label

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "derived" / "sdss_nearby_256"
IMG_DIR = OUT_DIR / "images"
FIG_DIR = ROOT / "figures"

IMG_SIZE = 256
THREAD_LOCAL = threading.local()
RATE_LOCK = threading.Lock()
LAST_REQ = [0.0]


def polite_wait(min_interval: float = 0.12) -> None:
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
        sess.headers.update({"User-Agent": "MergerTreeInfoLimit/0.6 (academic research)"})
        THREAD_LOCAL.session = sess
    return sess


def fetch_sdss_catalog() -> pd.DataFrame:
    cat_pq = OUT_DIR / "sdss_nearby_catalog.parquet"
    if cat_pq.exists():
        df = pd.read_parquet(cat_pq)
        print(f"[cached] Loaded {len(df):,} SDSS DR17 nearby galaxies from {cat_pq}", flush=True)
        return df

    print("Querying SDSS DR17 SkyServer for ultra-nearby giant galaxies (petroR50_r >= 7.5\")...", flush=True)
    q = """SELECT s.bestObjID AS objid, s.ra, s.dec, s.z,
                  g.lgm_tot_p50 AS log_mstar,
                  g.sfr_tot_p50 AS log_sfr,
                  p.petroR50_r AS re_arcsec,
                  p.expAB_r AS ba
           FROM SpecObj s
           JOIN galSpecExtra g ON s.specObjID = g.specObjID
           JOIN PhotoObj p ON s.bestObjID = p.objID
           WHERE s.z BETWEEN 0.001 AND 0.045
             AND p.petroR50_r BETWEEN 7.5 AND 120
             AND p.expAB_r BETWEEN 0.12 AND 1.0
             AND g.lgm_tot_p50 BETWEEN 8.5 AND 11.8
             AND g.sfr_tot_p50 > -5
           ORDER BY p.petroR50_r DESC"""
    r = requests.get(
        "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch",
        params={"cmd": q, "format": "csv"},
        timeout=90,
    )
    r.raise_for_status()
    lines = [ln for ln in r.text.splitlines() if not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)))
    df = df.drop_duplicates(subset=["objid"]).dropna().reset_index(drop=True)
    df["objid"] = df["objid"].astype(str)
    df["log_ssfr"] = df["log_sfr"] - df["log_mstar"]
    # Tight FOV = 4.6 * Re -> galaxy fills ~75-80% of 256x256 frame at native optical resolution!
    df["pixscale"] = np.clip(4.6 * df["re_arcsec"] / IMG_SIZE, 0.262, 1.80)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cat_pq, index=False)
    print(
        f"Fetched {len(df):,} nearby galaxies (median Re={df['re_arcsec'].median():.1f}\", "
        f"Re>=12\": {(df['re_arcsec']>=12).sum():,}, Re>=15\": {(df['re_arcsec']>=15).sum():,})",
        flush=True,
    )
    return df


def clean_and_validate_256(arr_u8: np.ndarray, re_arcsec: float, pixscale: float) -> tuple[np.ndarray, bool]:
    arr = arr_u8.astype(np.float32) / 255.0
    h, w, _ = arr.shape
    cy, cx = h // 2, w // 2

    # 1. Basic image quality: dark sky + bright central galaxy
    border = np.concatenate(
        [arr[:18, :, :].reshape(-1, 3), arr[-18:, :, :].reshape(-1, 3), arr[:, :18, :].reshape(-1, 3), arr[:, -18:, :].reshape(-1, 3)],
        axis=0,
    )
    b_med = float(np.median(border))
    b_std = float(np.std(border))
    c_mean = float(arr[cy - 28 : cy + 28, cx - 28 : cx + 28].mean())
    if c_mean < b_med + 0.045 or b_med > 0.16 or b_std > 0.14:
        return arr_u8, False

    # Subtract subtle residual sky floor
    sky = np.percentile(border, 55, axis=0).reshape(1, 1, 3)
    arr = np.clip((arr - sky) / np.maximum(1.0 - sky, 0.35), 0.0, 1.0)

    # Reject saturated magenta foreground-star artifacts
    magenta_frac = float(np.mean((arr[:, :, 0] > 0.90) & (arr[:, :, 2] > 0.90) & (arr[:, :, 1] < 0.35)))
    if magenta_frac > 0.0005:
        return arr_u8, False

    # 2. Connected-component isolation of central galaxy (zero stray background stars!)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mask = gaussian_filter(lum, sigma=1.3) > 0.030
    lbl, _ = label(mask)
    center_lbls = set(np.unique(lbl[cy - 16 : cy + 16, cx - 16 : cx + 16])) - {0}
    if not center_lbls:
        return arr_u8, False
    keep = binary_dilation(np.isin(lbl, list(center_lbls)), iterations=9)
    soft_keep = np.clip(gaussian_filter(keep.astype(np.float32), sigma=4.0) * 1.18, 0.0, 1.0)
    arr = arr * soft_keep[:, :, None]

    # 3. Tight crop if pixscale hit 0.262 floor (for Re ~ 7.5-14")
    fov_arcsec = 256.0 * pixscale
    target_fov = float(np.clip(4.6 * re_arcsec, 28.0, fov_arcsec))
    crop_px = int(round(256.0 * target_fov / fov_arcsec))
    crop_px = max(136, min(256, crop_px))
    s = (256 - crop_px) // 2
    crop = arr[s : s + crop_px, s : s + crop_px]

    # Smooth outer circular vignette
    ch, cw = crop.shape[:2]
    yy, xx = np.mgrid[0:ch, 0:cw]
    r = np.sqrt(((xx - (cw - 1) / 2.0) / (cw / 2.0)) ** 2 + ((yy - (ch - 1) / 2.0) / (ch / 2.0)) ** 2)
    vig = np.clip(1.0 - np.clip((r - 0.80) / 0.24, 0.0, 1.0) ** 2, 0.0, 1.0)
    crop = crop * vig[:, :, None]

    im = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    if crop_px < 256:
        im = im.resize((256, 256), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8), True


def fetch_one(row) -> tuple[str, str]:
    oid = row.objid
    dest = IMG_DIR / f"{oid}.png"
    if dest.exists() and dest.stat().st_size > 1500:
        return oid, "cached"

    sess = get_session()
    # Try Legacy Survey DR10 first (deepest g,r,i,z), fallback to DR9 for northern sky
    for layer in ("ls-dr10", "ls-dr9"):
        url = (
            f"https://www.legacysurvey.org/viewer/jpeg-cutout"
            f"?ra={row.ra:.6f}&dec={row.dec:.6f}&size={IMG_SIZE}&pixscale={row.pixscale:.3f}&layer={layer}"
        )
        for attempt in range(3):
            try:
                polite_wait(0.11)
                r = sess.get(url, timeout=30)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code != 200 or len(r.content) < 1200:
                    break
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                if img.size != (IMG_SIZE, IMG_SIZE):
                    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
                arr = np.asarray(img, dtype=np.uint8)
                if arr.max() < 25:
                    break  # Blank footprint in this layer -> try fallback layer
                cln, ok = clean_and_validate_256(arr, float(row.re_arcsec), float(row.pixscale))
                if ok:
                    Image.fromarray(cln).save(dest)
                    return oid, f"ok_{layer}"
                return oid, "low_quality"
            except Exception:
                if attempt == 2:
                    break
                time.sleep(1.5 * (attempt + 1))
    return oid, "miss"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_sdss_catalog()

    print(f"Fetching {len(df):,} crisp 256x256 nearby SDSS galaxies from Legacy Survey DR10/DR9...", flush=True)
    t0 = time.time()
    statuses = {}
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_one, r) for r in df.itertuples(index=False)]
        for fut in concurrent.futures.as_completed(futs):
            oid, st = fut.result()
            statuses[oid] = st
            done += 1
            if done % 300 == 0 or done == len(df):
                rate = done / max(time.time() - t0, 1e-3)
                eta = (len(df) - done) / max(rate, 1e-3)
                print(f"  Progress {done}/{len(df)} ({rate:.1f}/s, ETA {eta/60:.1f} min)", flush=True)

    df["img_status"] = df["objid"].map(statuses)
    ok_df = df[df["img_status"].isin(["ok_ls-dr10", "ok_ls-dr9", "cached"])].reset_index(drop=True)
    ok_df.to_parquet(OUT_DIR / "sdss_nearby_ok.parquet", index=False)

    # Visual preview of 24 ultra-nearby giant galaxies across angular sizes
    fig, axes = plt.subplots(4, 6, figsize=(11.5, 7.6), facecolor="black")
    idxs = np.linspace(0, min(len(ok_df) - 1, 2500), 24, dtype=int)
    for ax, i in zip(axes.flat, idxs):
        r = ok_df.iloc[i]
        ax.imshow(Image.open(IMG_DIR / f"{r.objid}.png"))
        ax.set_title(
            f"Re={r.re_arcsec:.1f}\" $M_*$={r.log_mstar:.1f} SFR={r.log_sfr:+.1f}",
            color="white",
            fontsize=6.5,
            pad=2,
        )
        ax.axis("off")
    fig.suptitle(
        f"Ultra-Nearby SDSS DR17 + Legacy DR10/DR9 Training Galaxies (N={len(ok_df):,}, Re >= 7.5\")",
        color="white",
        fontsize=10.5,
    )
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "preview_real_sdss_nearby_256.png", dpi=180, facecolor="black")
    plt.close(fig)

    print("Status summary:", pd.Series(list(statuses.values())).value_counts().to_dict(), flush=True)
    print(f"Ready: {len(ok_df):,} ultra-crisp 256x256 nearby galaxies in {IMG_DIR}", flush=True)


if __name__ == "__main__":
    main()
