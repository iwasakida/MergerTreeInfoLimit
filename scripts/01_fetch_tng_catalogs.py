#!/usr/bin/env python3
"""Fetch TNG100-1 Group Catalog observables for z=0, 0.5, 1.0 and build stratified sample."""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.integrate import quad
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DERIVED_DIR = ROOT / "data" / "derived"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"

BASE_URL = "https://www.tng-project.org/api/TNG100-1"
SNAPS = [99, 67, 50]  # z ~ 0.0, 0.5, 1.0
TARGET_PER_SNAP = 600

# TNG100-1 Planck 2015 cosmology
H0 = 67.74
LITTLE_H = H0 / 100.0
OMEGA_M = 0.3089
OMEGA_L = 0.6911
BOX_SIZE = 75000.0  # ckpc / h
Z_SOLAR = 0.0127

GROUP_FIELDS = [
    "GroupFirstSub",
    "Group_M_Crit200",
    "Group_R_Crit200",
    "GroupPos",
]
SUBHALO_FIELDS = [
    "SubhaloFlag",
    "SubhaloGrNr",
    "SubhaloMassType",
    "SubhaloMassInRadType",
    "SubhaloSFR",
    "SubhaloSFRinRad",
    "SubhaloStarMetallicity",
    "SubhaloHalfmassRadType",
    "SubhaloStellarPhotometrics",
    "SubhaloPos",
]


def cosmic_age_gyr(z: float) -> float:
    """Cosmic age in Gyr at redshift z for flat LCDM (Planck 2015)."""
    # 1 / H0 in Gyr: 977.792 / H0
    t_h = 977.7922216731282 / H0

    def integrand(zp: float) -> float:
        return 1.0 / ((1.0 + zp) * np.sqrt(OMEGA_M * (1.0 + zp) ** 3 + OMEGA_L))

    val, _ = quad(integrand, z, np.inf, epsabs=1e-10, epsrel=1e-10)
    return float(t_h * val)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_files() -> set[str]:
    if not MANIFEST_PATH.exists():
        return set()
    with MANIFEST_PATH.open("r", newline="") as f:
        return {row["filename"] for row in csv.DictReader(f)}


MANIFEST_LOCK = threading.Lock()


def append_manifest(source_url: str, rel_path: str, path: Path) -> None:
    with MANIFEST_LOCK:
        existing = load_manifest_files()
        if rel_path in existing:
            return
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_header = not MANIFEST_PATH.exists()
        with MANIFEST_PATH.open("a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(
                    ["source_url", "recorded_at_utc", "filename", "bytes", "sha256", "access_terms"]
                )
            writer.writerow(
                [
                    source_url,
                    datetime.now(timezone.utc).isoformat(),
                    rel_path,
                    path.stat().st_size,
                    sha256_file(path),
                    "https://www.tng-project.org/data/ (IllustrisTNG Public Data Release)",
                ]
            )


def download_file(session: requests.Session, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.relative_to(ROOT)}")
        append_manifest(url, str(dest.relative_to(ROOT / "data")), dest)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [fetch]  {url} -> {dest.relative_to(ROOT)}")
    with session.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    append_manifest(url, str(dest.relative_to(ROOT / "data")), dest)


def fetch_snapshots(session: requests.Session) -> pd.DataFrame:
    snaps_path = RAW_DIR / "snapshots_api.json"
    download_file(session, f"{BASE_URL}/snapshots/", snaps_path)
    snaps = json.loads(snaps_path.read_text())
    rows = []
    t0 = cosmic_age_gyr(0.0)
    for s in snaps:
        z = float(s["redshift"])
        age = cosmic_age_gyr(z)
        rows.append(
            {
                "snap": int(s["number"]),
                "redshift": z,
                "scale_factor": 1.0 / (1.0 + z),
                "age_gyr": age,
                "lookback_from_z0_gyr": t0 - age,
            }
        )
    df = pd.DataFrame(rows).sort_values("snap").reset_index(drop=True)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DERIVED_DIR / "snapshots.csv", index=False)
    return df


def fetch_groupcat_snap(session: requests.Session, snap: int) -> None:
    snap_dir = RAW_DIR / f"snap{snap}"
    tasks: list[tuple[str, Path]] = []
    for field in GROUP_FIELDS:
        tasks.append((f"{BASE_URL}/files/groupcat-{snap}/?Group={field}", snap_dir / f"{field}.hdf5"))
    for field in SUBHALO_FIELDS:
        tasks.append((f"{BASE_URL}/files/groupcat-{snap}/?Subhalo={field}", snap_dir / f"{field}.hdf5"))

    api_key = session.headers["api-key"]

    def _worker(item: tuple[str, Path]) -> None:
        url, dest = item
        s = requests.Session()
        s.headers.update({"api-key": api_key})
        download_file(s, url, dest)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_worker, tasks))


def read_h5_field(path: Path, group: str, field: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.asarray(f[group][field][:])


def build_snapshot_catalog(snap: int, z_obs: float) -> pd.DataFrame:
    snap_dir = RAW_DIR / f"snap{snap}"
    g_first = read_h5_field(snap_dir / "GroupFirstSub.hdf5", "Group", "GroupFirstSub")
    g_m200 = read_h5_field(snap_dir / "Group_M_Crit200.hdf5", "Group", "Group_M_Crit200")
    g_r200 = read_h5_field(snap_dir / "Group_R_Crit200.hdf5", "Group", "Group_R_Crit200")
    g_pos = read_h5_field(snap_dir / "GroupPos.hdf5", "Group", "GroupPos")

    s_flag = read_h5_field(snap_dir / "SubhaloFlag.hdf5", "Subhalo", "SubhaloFlag")
    s_grnr = read_h5_field(snap_dir / "SubhaloGrNr.hdf5", "Subhalo", "SubhaloGrNr")
    s_mtype = read_h5_field(snap_dir / "SubhaloMassType.hdf5", "Subhalo", "SubhaloMassType")
    s_mrad = read_h5_field(snap_dir / "SubhaloMassInRadType.hdf5", "Subhalo", "SubhaloMassInRadType")
    s_sfr = read_h5_field(snap_dir / "SubhaloSFR.hdf5", "Subhalo", "SubhaloSFR")
    s_sfr_rad = read_h5_field(snap_dir / "SubhaloSFRinRad.hdf5", "Subhalo", "SubhaloSFRinRad")
    s_zstar = read_h5_field(snap_dir / "SubhaloStarMetallicity.hdf5", "Subhalo", "SubhaloStarMetallicity")
    s_rhalf = read_h5_field(snap_dir / "SubhaloHalfmassRadType.hdf5", "Subhalo", "SubhaloHalfmassRadType")
    s_phot = read_h5_field(snap_dir / "SubhaloStellarPhotometrics.hdf5", "Subhalo", "SubhaloStellarPhotometrics")
    s_pos = read_h5_field(snap_dir / "SubhaloPos.hdf5", "Subhalo", "SubhaloPos")

    n_sub = len(s_flag)
    sub_ids = np.arange(n_sub, dtype=np.int64)

    # Convert stellar & gas mass (in 2*R_half for aperture observables, and total for reference)
    mstar_tot = s_mtype[:, 4].astype(np.float64) * 1e10 / LITTLE_H
    mgas_tot = s_mtype[:, 0].astype(np.float64) * 1e10 / LITTLE_H
    mstar_rad = s_mrad[:, 4].astype(np.float64) * 1e10 / LITTLE_H
    mgas_rad = s_mrad[:, 0].astype(np.float64) * 1e10 / LITTLE_H
    re_kpc = s_rhalf[:, 4].astype(np.float64) / LITTLE_H / (1.0 + z_obs)

    valid = (
        (s_flag == 1)
        & (mstar_tot >= 10**9.5)
        & (mstar_rad > 0)
        & (re_kpc > 0)
        & (s_zstar > 0)
        & (s_grnr >= 0)
        & (s_grnr < len(g_first))
        & np.all(np.isfinite(s_phot), axis=1)
    )

    idx = np.where(valid)[0]
    pos_sel = np.mod(s_pos[idx].astype(np.float64), BOX_SIZE)

    # 3D 5th-nearest-neighbor density (in physical Mpc^-3) among M* >= 10^9.5 galaxies
    tree = cKDTree(pos_sel, boxsize=BOX_SIZE)
    dists, _ = tree.query(pos_sel, k=6)  # k=1 is self
    r5_cmpc = np.maximum(dists[:, 5] / 1000.0 / LITTLE_H, 1e-3)
    rho5 = 5.0 / ((4.0 / 3.0) * np.pi * r5_cmpc**3)

    grnr_sel = s_grnr[idx]
    is_central = (g_first[grnr_sel] == sub_ids[idx]).astype(np.int8)
    m200 = np.maximum(g_m200[grnr_sel].astype(np.float64) * 1e10 / LITTLE_H, 1e8)
    r200 = np.maximum(g_r200[grnr_sel].astype(np.float64), 1e-3)

    # Periodic separation from FoF group center
    dpos = pos_sel - np.mod(g_pos[grnr_sel].astype(np.float64), BOX_SIZE)
    dpos -= BOX_SIZE * np.round(dpos / BOX_SIZE)
    r_dist = np.linalg.norm(dpos, axis=1)
    r_over_r200 = np.where(is_central == 1, 0.0, r_dist / r200)

    mstar_s = mstar_tot[idx]
    mgas_s = mgas_tot[idx]
    sfr_s = np.maximum(s_sfr_rad[idx].astype(np.float64), 0.0)
    ssfr_s = np.clip(sfr_s / mstar_s, 1e-13, 1e-7)
    fgas_s = mgas_s / np.maximum(mgas_s + mstar_s, 1.0)
    phot_s = s_phot[idx].astype(np.float64)

    # Spatial block (3x3x3 = 27 blocks of 25 cMpc/h) for leak-free splitting across snaps & FoF
    gpos_wrap = np.mod(g_pos[grnr_sel].astype(np.float64), BOX_SIZE)
    bx = np.clip((gpos_wrap[:, 0] / (BOX_SIZE / 3.0)).astype(int), 0, 2)
    by = np.clip((gpos_wrap[:, 1] / (BOX_SIZE / 3.0)).astype(int), 0, 2)
    bz = np.clip((gpos_wrap[:, 2] / (BOX_SIZE / 3.0)).astype(int), 0, 2)
    spatial_block = bx * 9 + by * 3 + bz

    df = pd.DataFrame(
        {
            "snap": snap,
            "z_obs": z_obs,
            "subfind_id": sub_ids[idx],
            "fof_id": grnr_sel.astype(np.int64),
            "spatial_block": spatial_block.astype(np.int32),
            "is_central": is_central,
            "log_mstar": np.log10(mstar_s),
            "log_mstar_rad": np.log10(mstar_rad[idx]),
            "log_sfr": np.log10(np.maximum(sfr_s, 1e-4)),
            "log_ssfr": np.log10(ssfr_s),
            "f_gas": fgas_s,
            "f_gas_rad": mgas_rad[idx] / np.maximum(mgas_rad[idx] + mstar_rad[idx], 1.0),
            "log_zstar": np.log10(s_zstar[idx].astype(np.float64) / Z_SOLAR),
            "log_re_kpc": np.log10(re_kpc[idx]),
            "color_ub": phot_s[:, 0] - phot_s[:, 1],
            "color_gr": phot_s[:, 4] - phot_s[:, 5],
            "color_ri": phot_s[:, 5] - phot_s[:, 6],
            "color_iz": phot_s[:, 6] - phot_s[:, 7],
            "log_m200": np.log10(m200),
            "r_over_r200": np.clip(r_over_r200, 0.0, 5.0),
            "log_rho5": np.log10(rho5),
        }
    )
    return df


def assign_splits_and_sample(
    pool: pd.DataFrame,
    target_per_snap: int = TARGET_PER_SNAP,
    cached_keys: set[tuple[int, int]] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Deterministic spatial block split: 19 train, 4 val, 4 test (27 blocks total)
    blocks = np.arange(27)
    rng.shuffle(blocks)
    train_blocks = set(blocks[:19])
    val_blocks = set(blocks[19:23])
    test_blocks = set(blocks[23:27])

    def map_split(b: int) -> str:
        if b in train_blocks:
            return "train"
        if b in val_blocks:
            return "val"
        return "test"

    pool = pool.copy()
    pool["split"] = pool["spatial_block"].map(map_split)
    cached_keys = cached_keys or set()

    # Stratified sample across mass bins within each snapshot, preserving already-cached galaxies
    mass_bins = [(9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 13.0)]
    selected_parts = []
    for snap in SNAPS:
        sub = pool[pool["snap"] == snap]
        per_bin_target = target_per_snap // len(mass_bins)
        picked_idx = []
        remaining_quota = target_per_snap
        # Start from highest mass bin so rare massive galaxies are well represented
        for lo, hi in reversed(mass_bins):
            in_bin = sub[(sub["log_mstar"] >= lo) & (sub["log_mstar"] < hi)]
            cached_in_bin = [
                idx for idx, sid in zip(in_bin.index, in_bin["subfind_id"])
                if (int(snap), int(sid)) in cached_keys
            ]
            uncached_in_bin = [idx for idx in in_bin.index if idx not in set(cached_in_bin)]
            n_take = min(len(in_bin), per_bin_target)
            chosen = list(cached_in_bin[:n_take])
            need = n_take - len(chosen)
            if need > 0 and uncached_in_bin:
                extra = rng.choice(np.array(uncached_in_bin), size=min(need, len(uncached_in_bin)), replace=False)
                chosen.extend(extra.tolist())
            picked_idx.extend(chosen)
            remaining_quota -= len(chosen)
        # Also keep any cached galaxy in this snap not yet picked
        picked_set = set(picked_idx)
        for idx, sid in zip(sub.index, sub["subfind_id"]):
            if remaining_quota <= 0:
                break
            if (int(snap), int(sid)) in cached_keys and idx not in picked_set:
                picked_idx.append(idx)
                picked_set.add(idx)
                remaining_quota -= 1
        if remaining_quota > 0:
            leftover = sub.drop(index=picked_idx)
            n_extra = min(len(leftover), remaining_quota)
            if n_extra > 0:
                chosen = rng.choice(leftover.index.to_numpy(), size=n_extra, replace=False)
                picked_idx.extend(chosen.tolist())
        selected_parts.append(pool.loc[picked_idx])

    sample = pd.concat(selected_parts, ignore_index=True)
    return sample


def main() -> None:
    import argparse
    import sqlite3

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-per-snap", type=int, default=TARGET_PER_SNAP)
    parser.add_argument("--resample-only", action="store_true")
    args = parser.parse_args()

    cache_db = DERIVED_DIR / "sublink_trees_cache.sqlite"
    cached_keys: set[tuple[int, int]] = set()
    if cache_db.exists():
        with sqlite3.connect(cache_db) as conn:
            rows = conn.execute("SELECT snap, subfind_id FROM pruned_trees WHERE status='ok'").fetchall()
            cached_keys = {(int(r[0]), int(r[1])) for r in rows}

    if args.resample_only:
        pool = pd.read_parquet(DERIVED_DIR / "observables_pool.parquet")
        sample = assign_splits_and_sample(pool, target_per_snap=args.target_per_snap, cached_keys=cached_keys, seed=42)
        sample.to_parquet(DERIVED_DIR / "sample_galaxies.parquet", index=False)
        print(f"Resampled from cached pool (preserved {len(cached_keys):,} cached trees):")
        print(sample.groupby(["snap", "split"]).size().unstack(fill_value=0))
        print(f"Total selected galaxies: {len(sample):,}")
        return

    api_key = os.environ.get("TNG_API_KEY")
    if not api_key:
        raise RuntimeError("TNG_API_KEY is not set. Pass --env-file ../GalaxyMergerMemory/.env.tng")

    session = requests.Session()
    session.headers.update({"api-key": api_key})

    print("1. Fetching snapshot metadata...")
    snaps_df = fetch_snapshots(session)
    z_map = dict(zip(snaps_df["snap"], snaps_df["redshift"]))

    all_pools = []
    for snap in SNAPS:
        print(f"2. Fetching Group Catalog for snap {snap} (z={z_map[snap]:.3f})...")
        fetch_groupcat_snap(session, snap)
        df_snap = build_snapshot_catalog(snap, z_map[snap])
        print(f"   Valid galaxies (log M* >= 9.5): {len(df_snap):,}")
        all_pools.append(df_snap)

    pool = pd.concat(all_pools, ignore_index=True)
    pool.to_parquet(DERIVED_DIR / "observables_pool.parquet", index=False)

    sample = assign_splits_and_sample(pool, target_per_snap=args.target_per_snap, cached_keys=cached_keys, seed=42)
    sample.to_parquet(DERIVED_DIR / "sample_galaxies.parquet", index=False)

    print("\nSample summary:")
    print(sample.groupby(["snap", "split"]).size().unstack(fill_value=0))
    print(f"Total selected galaxies: {len(sample):,}")


if __name__ == "__main__":
    main()
