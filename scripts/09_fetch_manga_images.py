#!/usr/bin/env python3
"""Build a real-galaxy (M*, SFR) + Legacy Surveys DR9 RGB image dataset from MaNGA DR17."""

from __future__ import annotations

import concurrent.futures
import io
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIFF_DIR = ROOT / "data" / "derived" / "manga_diffusion"
IMG_DIR = DIFF_DIR / "images"

DRPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/drpall-v3_1_1.fits")
DAPALL = Path("/Users/daiki/Desktop/研究/GalaxyPhysicalTaxonomy/data/raw/dapall-v3_1_1-3.1.0.fits")

TARGET_N = 2000
IMG_SIZE = 64
THREAD_LOCAL = threading.local()


def get_session() -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "MergerTreeInfoLimit/0.1 (research)"})
        THREAD_LOCAL.session = sess
    return sess


def build_manga_catalog() -> pd.DataFrame:
    # Read FITS via astropy using subprocess if not installed in this venv, or direct import
    try:
        from astropy.io import fits
    except ImportError:
        raise RuntimeError("Install astropy or run with astropy-enabled python")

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
    m["mstar_msun"] = m["mstar_h2"] / 0.49  # h=0.7
    valid = (
        (m["mstar_msun"] >= 10**8.8)
        & (m["mstar_msun"] <= 10**12.0)
        & (m["z"] > 0.008)
        & (m["z"] < 0.075)
        & (m["re_arcsec"] >= 2.5)
        & (m["re_arcsec"] <= 30.0)
        & (m["sfr"] >= 0.0)
        & np.isfinite(m["ra"])
        & np.isfinite(m["dec"])
    )
    v = m[valid].copy().reset_index(drop=True)
    v["log_mstar"] = np.log10(v["mstar_msun"])
    v["log_sfr"] = np.log10(np.maximum(v["sfr"], 1e-4))
    v["log_ssfr"] = v["log_sfr"] - v["log_mstar"]

    # Adaptive pixscale so the galaxy fills ~55% of the 64x64 frame cleanly
    # Total FOV = 64 * pixscale ~ 6.5 * re_arcsec -> pixscale ~ 6.5 * re_arcsec / 64
    v["pixscale"] = np.clip(6.5 * v["re_arcsec"] / IMG_SIZE, 0.262, 1.2)

    # 2D stratified sampling across (log_mstar x log_sfr) 4x4 grid so all galaxy types are rich
    rng = np.random.default_rng(42)
    v["_mb"] = pd.qcut(v["log_mstar"], q=4, labels=False, duplicates="drop")
    v["_sb"] = pd.qcut(v["log_sfr"], q=4, labels=False, duplicates="drop")
    groups = v.groupby(["_mb", "_sb"])
    per_cell = max(1, TARGET_N // len(groups))
    picked = []
    for _, g in groups:
        n_take = min(len(g), per_cell)
        picked.append(g.sample(n=n_take, random_state=42))
    sel = pd.concat(picked, ignore_index=True)
    if len(sel) < TARGET_N:
        rem = v[~v["plateifu"].isin(set(sel["plateifu"]))]
        extra = rem.sample(n=min(len(rem), TARGET_N - len(sel)), random_state=42)
        sel = pd.concat([sel, extra], ignore_index=True)
    sel = sel.drop(columns=["_mb", "_sb"]).reset_index(drop=True)
    return sel


def fetch_one_image(row) -> tuple[str, str]:
    pid = row.plateifu
    dest = IMG_DIR / f"{pid}.png"
    if dest.exists() and dest.stat().st_size > 200:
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
            # Filter out blank / saturated / corrupted cutouts
            if arr.std() < 4.0 or arr.mean() > 200.0:
                return pid, "blank"
            img.save(dest)
            return pid, "ok"
        except Exception as exc:
            if attempt == 2:
                return pid, f"err:{type(exc).__name__}"
            time.sleep(1.5 * (attempt + 1))
    return pid, "err:retry"


def main() -> None:
    DIFF_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    cat_path = DIFF_DIR / "manga_sample.parquet"
    if cat_path.exists():
        sel = pd.read_parquet(cat_path)
    else:
        sel = build_manga_catalog()
        sel.to_parquet(cat_path, index=False)
    print(f"Prepared MaNGA stratified sample: {len(sel)} real galaxies")

    t0 = time.time()
    statuses = {}
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_one_image, r) for r in sel.itertuples(index=False)]
        for fut in concurrent.futures.as_completed(futs):
            pid, st = fut.result()
            statuses[pid] = st
            done += 1
            if done % 200 == 0 or done == len(sel):
                rate = done / max(time.time() - t0, 1e-3)
                print(f"  Fetched {done}/{len(sel)} ({rate:.1f}/s)", flush=True)

    sel["img_status"] = sel["plateifu"].map(statuses)
    ok_df = sel[sel["img_status"].isin(["ok", "cached"])].reset_index(drop=True)
    ok_df.to_parquet(DIFF_DIR / "manga_images_ok.parquet", index=False)

    # Also pack all images into a single fast numpy array (N, 64, 64, 3) uint8 for instant training!
    imgs = np.stack(
        [np.asarray(Image.open(IMG_DIR / f"{pid}.png").convert("RGB"), dtype=np.uint8) for pid in ok_df["plateifu"]],
        axis=0,
    )
    np.savez_compressed(
        DIFF_DIR / "manga_dataset_64.npz",
        images=imgs,
        log_mstar=ok_df["log_mstar"].to_numpy(dtype=np.float32),
        log_sfr=ok_df["log_sfr"].to_numpy(dtype=np.float32),
        log_ssfr=ok_df["log_ssfr"].to_numpy(dtype=np.float32),
        plateifu=ok_df["plateifu"].to_numpy(),
    )
    print(f"Status summary: {pd.Series(list(statuses.values())).value_counts().to_dict()}")
    print(f"Packed {len(imgs)} real galaxy images -> {DIFF_DIR / 'manga_dataset_64.npz'}")


if __name__ == "__main__":
    main()
