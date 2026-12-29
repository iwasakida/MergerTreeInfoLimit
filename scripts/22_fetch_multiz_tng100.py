#!/usr/bin/env python3
"""Fast multi-redshift TNG100-1 dataset builder covering 0 <= z_obs <= 3.

Uses TNG REST API subhalo list + direct SubLink_gal full.hdf5 extraction (avoiding slow groupcat
HDF5 slicer 504 timeouts) while reusing all 9,858 already-cached v1 trees at z=0.0, 0.5, 1.0!

Training/Val/Test snapshots:
  snap 99 (z=0.000), 67 (z=0.503), 50 (z=0.997) [reusing cached 9,858 trees]
  snap 33 (z=2.002), 25 (z=3.008)               [newly fetched via SubLink_gal]

Strictly unseen held-out snapshots (never used in training; for OOD redshift calibration):
  snap 84 (z=0.197, SDSS/DESI-like)
  snap 40 (z=1.496, Cosmic Noon / JWST-like)
  snap 29 (z=2.444, JWST high-z)
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = ROOT / "data" / "derived"
V2_CACHE_DB = DERIVED_DIR / "sublink_trees_v2_cache.sqlite"
BASE_URL = "https://www.tng-project.org/api/TNG100-1"

LITTLE_H = 0.6774
BOX_SIZE = 75000.0  # ckpc / h
Z_SOLAR = 0.0127
T_GRID = np.arange(0.0, 7.01, 0.5, dtype=np.float32)  # 15 steps: 0.0 .. 7.0 Gyr
N_STEPS = len(T_GRID)
MAX_MERGERS_PER_STEP = 2
MIN_MERGER_MU = 0.05
MIN_COSMIC_AGE_GYR = 0.50  # z ~ 9.5

NEW_TRAIN_SNAPS = [33, 25]
UNSEEN_SNAPS = [84, 40, 29]
NEW_SNAPS = NEW_TRAIN_SNAPS + UNSEEN_SNAPS

TARGET_PER_SNAP = {
    33: 900,
    25: 550,
    84: 260,
    40: 260,
    29: 220,
}

DB_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()


def load_tng_api_key() -> str:
    key = os.environ.get("TNG_API_KEY")
    if key:
        return key.strip()
    env_file = ROOT.parent / "GalaxyMergerMemory" / ".env.tng"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("TNG_API_KEY="):
                return line.strip().split("=", 1)[1].strip()
    raise RuntimeError("TNG_API_KEY not found in env or ../GalaxyMergerMemory/.env.tng")


def get_session(api_key: str) -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"api-key": api_key})
        THREAD_LOCAL.session = sess
    return sess


def init_v2_cache(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pruned_trees_v2 (
                snap INTEGER NOT NULL,
                subfind_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT,
                PRIMARY KEY (snap, subfind_id)
            )
            """
        )
        conn.commit()


def compute_pair_fgas_from_components(
    fgas_pri: np.ndarray, fgas_sec: np.ndarray, log_mu: np.ndarray
) -> np.ndarray:
    """Exact algebraic reconstruction of pair gas fraction from (f_gas_pri, f_gas_sec, log10(mu))."""
    fp = np.clip(fgas_pri, 0.0, 0.995)
    fs = np.clip(fgas_sec, 0.0, 0.995)
    mu = np.power(10.0, np.clip(log_mu, -3.0, 0.0))
    rp = fp / (1.0 - fp)
    rs = fs / (1.0 - fs)
    num = rp + mu * rs
    den = (1.0 + rp) + mu * (1.0 + rs)
    return np.clip(num / np.maximum(den, 1e-8), 0.0, 1.0).astype(np.float32)


def extract_pruned_tree_v2(
    hdf5_bytes: bytes,
    snap_obs: int,
    snap_age_map: dict[int, float],
    z_obs: float | None = None,
) -> dict:
    """Extract observables at root + MPB trajectory + Rodriguez-Gomez+2015 merger branches with f_gas_pair."""
    with h5py.File(io.BytesIO(hdf5_bytes), "r") as f:
        sub_ids = f["SubhaloID"][:]
        fp_ids = f["FirstProgenitorID"][:]
        np_ids = f["NextProgenitorID"][:]
        snaps = f["SnapNum"][:]
        mtype = f["SubhaloMassType"][:]
        mrad = f["SubhaloMassInRadType"][:] if "SubhaloMassInRadType" in f else mtype
        sfr = f["SubhaloSFR"][:]
        sfr_rad = f["SubhaloSFRinRad"][:] if "SubhaloSFRinRad" in f else sfr
        zstar = f["SubhaloStarMetallicity"][:]
        rhalf = f["SubhaloHalfmassRadType"][:]
        phot = f["SubhaloStellarPhotometrics"][:] if "SubhaloStellarPhotometrics" in f else None
        pos = f["SubhaloPos"][:] if "SubhaloPos" in f else None
        grnr = f["SubhaloGrNr"][:] if "SubhaloGrNr" in f else None
        g_first = f["GroupFirstSub"][:] if "GroupFirstSub" in f else None
        g_m200 = f["Group_M_Crit200"][:] if "Group_M_Crit200" in f else None
        g_r200 = f["Group_R_Crit200"][:] if "Group_R_Crit200" in f else None
        g_pos = f["GroupPos"][:] if "GroupPos" in f else None
        sf_id = f["SubfindID"][:] if "SubfindID" in f else None
        main_leaf_id = int(f["MainLeafProgenitorID"][0])

    id_to_idx = {int(sid): i for i, sid in enumerate(sub_ids)}
    age_obs = snap_age_map[snap_obs]

    # Root observables (index 0)
    obs_dict: dict = {}
    if z_obs is not None and pos is not None:
        mstar_0_tot = max(float(mtype[0, 4]) * 1e10 / LITTLE_H, 1e5)
        mgas_0_tot = max(float(mtype[0, 0]) * 1e10 / LITTLE_H, 0.0)
        mstar_0_rad = max(float(mrad[0, 4]) * 1e10 / LITTLE_H, 1e5)
        mgas_0_rad = max(float(mrad[0, 0]) * 1e10 / LITTLE_H, 0.0)
        sfr_0 = max(float(sfr_rad[0]), 0.0)
        ssfr_0 = float(np.clip(sfr_0 / mstar_0_tot, 1e-13, 1e-7))
        re_kpc = max(float(rhalf[0, 4]) / LITTLE_H / (1.0 + z_obs), 0.05)
        zstar_0 = max(float(zstar[0]), 1e-5)
        pos0 = np.mod(pos[0].astype(np.float64), BOX_SIZE)
        gpos0 = np.mod(g_pos[0].astype(np.float64), BOX_SIZE) if g_pos is not None else pos0
        is_c = int(int(g_first[0]) == int(sf_id[0])) if (g_first is not None and sf_id is not None) else 1
        m200_0 = max(float(g_m200[0]) * 1e10 / LITTLE_H, 1e8) if g_m200 is not None else 1e11
        r200_0 = max(float(g_r200[0]), 1e-3) if g_r200 is not None else 100.0
        dpos = pos0 - gpos0
        dpos -= BOX_SIZE * np.round(dpos / BOX_SIZE)
        r_over_r200 = 0.0 if is_c == 1 else float(np.clip(np.linalg.norm(dpos) / r200_0, 0.0, 5.0))

        bx = int(np.clip(gpos0[0] / (BOX_SIZE / 3.0), 0, 2))
        by = int(np.clip(gpos0[1] / (BOX_SIZE / 3.0), 0, 2))
        bz = int(np.clip(gpos0[2] / (BOX_SIZE / 3.0), 0, 2))
        spatial_block = bx * 9 + by * 3 + bz

        phot0 = phot[0].astype(np.float64) if phot is not None else np.zeros(8)
        obs_dict = {
            "fof_id": int(grnr[0]) if grnr is not None else -1,
            "spatial_block": spatial_block,
            "is_central": is_c,
            "log_mstar": float(np.log10(mstar_0_tot)),
            "log_mstar_rad": float(np.log10(mstar_0_rad)),
            "log_sfr": float(np.log10(max(sfr_0, 1e-4))),
            "log_ssfr": float(np.log10(ssfr_0)),
            "f_gas": float(mgas_0_tot / max(mgas_0_tot + mstar_0_tot, 1.0)),
            "f_gas_rad": float(mgas_0_rad / max(mgas_0_rad + mstar_0_rad, 1.0)),
            "log_zstar": float(np.log10(zstar_0 / Z_SOLAR)),
            "log_re_kpc": float(np.log10(re_kpc)),
            "color_ub": float(phot0[0] - phot0[1]),
            "color_gr": float(phot0[4] - phot0[5]),
            "color_ri": float(phot0[5] - phot0[6]),
            "color_iz": float(phot0[6] - phot0[7]),
            "log_m200": float(np.log10(m200_0)),
            "r_over_r200": r_over_r200,
            "pos_x": float(pos0[0]),
            "pos_y": float(pos0[1]),
            "pos_z": float(pos0[2]),
            "phot_valid": bool(np.all(np.isfinite(phot0)) and np.all(np.abs(phot0) < 1e4)),
        }

    # 1. Walk Main Progenitor Branch (MPB)
    mpb_indices: list[int] = []
    mpb_snap_to_idx: dict[int, int] = {}
    cur = 0
    while cur is not None:
        mpb_indices.append(cur)
        mpb_snap_to_idx[int(snaps[cur])] = cur
        fp = int(fp_ids[cur])
        cur = id_to_idx.get(fp) if fp != -1 else None

    mpb_arr = np.array(mpb_indices, dtype=np.int64)
    mpb_snaps = snaps[mpb_arr]
    mpb_ages = np.array([snap_age_map[int(s)] for s in mpb_snaps], dtype=np.float64)
    mpb_tlb = age_obs - mpb_ages

    mstar_mpb = np.maximum(mtype[mpb_arr, 4].astype(np.float64) * 1e10 / LITTLE_H, 1e5)
    mgas_mpb = np.maximum(mtype[mpb_arr, 0].astype(np.float64) * 1e10 / LITTLE_H, 0.0)
    sfr_mpb = np.maximum(sfr[mpb_arr].astype(np.float64), 0.0)
    zstar_mpb = np.clip(zstar[mpb_arr].astype(np.float64) / Z_SOLAR, 10**-2.5, 10**1.0)

    mstar_0 = mstar_mpb[0]
    dlog_mstar_mpb = np.clip(np.log10(mstar_mpb / mstar_0), -3.5, 0.5)
    fgas_mpb = mgas_mpb / np.maximum(mgas_mpb + mstar_mpb, 1.0)
    log_ssfr_mpb = np.log10(np.clip(sfr_mpb / mstar_mpb, 1e-13, 1e-7))
    log_zstar_mpb = np.log10(zstar_mpb)

    max_mpb_tlb = float(mpb_tlb[-1])
    valid_mask = np.zeros(N_STEPS, dtype=bool)
    mpb_features = np.zeros((N_STEPS, 4), dtype=np.float32)

    for k, tk in enumerate(T_GRID):
        if age_obs - float(tk) < MIN_COSMIC_AGE_GYR:
            continue
        if tk <= max_mpb_tlb + 0.25:
            valid_mask[k] = True
            mpb_features[k, 0] = float(np.interp(tk, mpb_tlb, dlog_mstar_mpb))
            mpb_features[k, 1] = float(np.interp(tk, mpb_tlb, fgas_mpb))
            mpb_features[k, 2] = float(np.interp(tk, mpb_tlb, log_ssfr_mpb))
            mpb_features[k, 3] = float(np.interp(tk, mpb_tlb, log_zstar_mpb))

    thresh_50 = np.log10(0.5)
    below = np.where(dlog_mstar_mpb <= thresh_50)[0]
    if len(below) > 0:
        i_hi = int(below[0])
        if i_hi == 0:
            t50_gyr = 0.0
        else:
            i_lo = i_hi - 1
            y0, y1 = dlog_mstar_mpb[i_lo], dlog_mstar_mpb[i_hi]
            frac = (thresh_50 - y0) / (y1 - y0) if y1 != y0 else 0.0
            t50_gyr = float(mpb_tlb[i_lo] + np.clip(frac, 0.0, 1.0) * (mpb_tlb[i_hi] - mpb_tlb[i_lo]))
    else:
        t50_gyr = float(max_mpb_tlb)

    # 2. Extract Merger Branches along MPB with BOTH-galaxies f_gas_pair
    raw_mergers: list[tuple[float, float, float, float]] = []
    for idx in mpb_indices:
        fp = int(fp_ids[idx])
        if fp == -1 or fp not in id_to_idx:
            continue
        t_merge_lb = age_obs - snap_age_map[int(snaps[idx])]
        if t_merge_lb <= 0.0 or t_merge_lb > float(T_GRID[-1]):
            continue
        np_id = int(np_ids[id_to_idx[fp]])
        while np_id != -1 and np_id in id_to_idx:
            sec_idx = id_to_idx[np_id]
            best_idx = sec_idx
            best_mstar = float(mtype[sec_idx, 4])
            walk = sec_idx
            steps_walked = 0
            while walk is not None and steps_walked < 40:
                m_cur = float(mtype[walk, 4])
                if m_cur > best_mstar:
                    best_mstar = m_cur
                    best_idx = walk
                sfp = int(fp_ids[walk])
                walk = id_to_idx.get(sfp) if sfp != -1 else None
                steps_walked += 1

            if best_mstar > 0.0:
                pri_idx = mpb_snap_to_idx.get(int(snaps[best_idx]), id_to_idx[fp])
                m_pri = float(mtype[pri_idx, 4])
                if m_pri > 0.0:
                    mu = min(best_mstar, m_pri) / max(best_mstar, m_pri)
                    if mu >= MIN_MERGER_MU:
                        m_sec_gas = max(float(mtype[best_idx, 0]), 0.0)
                        m_pri_gas = max(float(mtype[pri_idx, 0]), 0.0)
                        fg_s = m_sec_gas / max(m_sec_gas + best_mstar, 1e-12)
                        fg_p = (m_pri_gas + m_sec_gas) / max(m_pri_gas + m_sec_gas + m_pri + best_mstar, 1e-12)
                        raw_mergers.append((float(t_merge_lb), float(mu), float(fg_s), float(fg_p)))
            np_id = int(np_ids[sec_idx])

    n_mergers = np.zeros(N_STEPS, dtype=np.int32)
    merger_log_mu = np.zeros((N_STEPS, MAX_MERGERS_PER_STEP), dtype=np.float32)
    merger_fgas = np.zeros((N_STEPS, MAX_MERGERS_PER_STEP), dtype=np.float32)
    merger_fgas_pair = np.zeros((N_STEPS, MAX_MERGERS_PER_STEP), dtype=np.float32)

    for k in range(1, N_STEPS):
        if not valid_mask[k]:
            continue
        lo, hi = float(T_GRID[k - 1]), float(T_GRID[k])
        in_bin = [m for m in raw_mergers if (lo < m[0] <= hi)]
        if in_bin:
            in_bin.sort(key=lambda x: x[1], reverse=True)
            chosen = in_bin[:MAX_MERGERS_PER_STEP]
            n_mergers[k] = len(chosen)
            for m_i, (_, mu, fg_s, fg_p) in enumerate(chosen):
                merger_log_mu[k, m_i] = float(np.log10(mu))
                merger_fgas[k, m_i] = float(fg_s)
                merger_fgas_pair[k, m_i] = float(fg_p)

    return {
        "main_leaf_id": main_leaf_id,
        "t50_gyr": t50_gyr,
        "valid_mask": valid_mask.tolist(),
        "mpb_features": np.round(mpb_features, 5).tolist(),
        "n_mergers": n_mergers.tolist(),
        "merger_log_mu": np.round(merger_log_mu, 5).tolist(),
        "merger_fgas": np.round(merger_fgas, 5).tolist(),
        "merger_fgas_pair": np.round(merger_fgas_pair, 5).tolist(),
        "obs": obs_dict,
    }


def fetch_subhalo_ids_for_snap(session: requests.Session, snap: int, target_n: int) -> tuple[list[int], int]:
    """Use fast TNG REST API to get stratified subhalo IDs with M* >= 10^9.5."""
    min_mstar_code = (10**9.5) * LITTLE_H / 1e10  # ~0.2142
    url = f"{BASE_URL}/snapshots/{snap}/subhalos/?mass_stars__gt={min_mstar_code:.5f}&subhaloflag=1&limit=10000&order_by=-mass_stars"
    r = session.get(url, timeout=60)
    r.raise_for_status()
    j = r.json()
    total_count = int(j["count"])
    results = j["results"]
    if len(results) <= target_n:
        return [int(x["id"]) for x in results], total_count
    # Stratified pick across mass rank so both massive and low-mass galaxies are well covered
    idx = np.linspace(0, len(results) - 1, target_n, dtype=int)
    return [int(results[i]["id"]) for i in idx], total_count


def fetch_one_v2(
    api_key: str, snap: int, subfind_id: int, snap_age_map: dict[int, float], z_obs: float
) -> tuple[int, int, str, str | None]:
    url = f"{BASE_URL}/snapshots/{snap}/subhalos/{subfind_id}/sublink_gal/full.hdf5"
    sess = get_session(api_key)
    for attempt in range(4):
        try:
            r = sess.get(url, timeout=90)
            if r.status_code == 404:
                return (snap, subfind_id, "not_found", None)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            parsed = extract_pruned_tree_v2(r.content, snap, snap_age_map, z_obs=z_obs)
            return (snap, subfind_id, "ok", json.dumps(parsed))
        except Exception as exc:
            if attempt == 3:
                return (snap, subfind_id, f"error:{type(exc).__name__}", None)
            time.sleep(1.5 * (attempt + 1))
    return (snap, subfind_id, "error:retries", None)


def assign_spatial_split(spatial_block: pd.Series, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    blocks = np.arange(27)
    rng.shuffle(blocks)
    train_blocks = set(blocks[:19])
    val_blocks = set(blocks[19:23])
    return spatial_block.map(lambda b: "train" if b in train_blocks else ("val" if b in val_blocks else "test"))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    api_key = load_tng_api_key()
    session = requests.Session()
    session.headers.update({"api-key": api_key})

    snaps_df = pd.read_csv(DERIVED_DIR / "snapshots.csv")
    z_map = dict(zip(snaps_df["snap"].astype(int), snaps_df["redshift"].astype(float)))
    age_map = dict(zip(snaps_df["snap"].astype(int), snaps_df["age_gyr"].astype(float)))

    init_v2_cache(V2_CACHE_DB)
    with sqlite3.connect(V2_CACHE_DB) as conn:
        cached_v2 = {(int(r[0]), int(r[1])) for r in conn.execute("SELECT snap, subfind_id FROM pruned_trees_v2").fetchall()}

    selected_items: list[tuple[int, int]] = []
    pool_counts: dict[int, int] = {}
    for snap in NEW_SNAPS:
        ids, tot_cnt = fetch_subhalo_ids_for_snap(session, snap, TARGET_PER_SNAP[snap])
        pool_counts[snap] = tot_cnt
        print(f"Snap {snap} (z={z_map[snap]:.3f}, age={age_map[snap]:.2f} Gyr): pool={tot_cnt:,}, selected={len(ids):,}", flush=True)
        for sid in ids:
            selected_items.append((snap, sid))

    todo = [(s, i) for (s, i) in selected_items if (s, i) not in cached_v2]
    print(f"\nTotal new-snap galaxies: {len(selected_items):,}, cached: {len(selected_items)-len(todo):,}, to fetch: {len(todo):,}", flush=True)

    if todo:
        t0 = time.time()
        done = 0
        batch: list[tuple[int, int, str, str | None]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_one_v2, api_key, snap, sid, age_map, z_map[snap]) for snap, sid in todo]
            for fut in concurrent.futures.as_completed(futs):
                batch.append(fut.result())
                done += 1
                if len(batch) >= 25 or done == len(todo):
                    with DB_LOCK, sqlite3.connect(V2_CACHE_DB) as conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO pruned_trees_v2 (snap, subfind_id, status, payload_json) VALUES (?, ?, ?, ?)",
                            batch,
                        )
                        conn.commit()
                    batch.clear()
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 1e-3)
                    eta = (len(todo) - done) / max(rate, 1e-3)
                    print(f"  Fetched {done}/{len(todo)} ({rate:.1f}/s, ETA {eta/60:.1f} min)", flush=True)

    # Assemble unified v2 dataset: v1 (snaps 99, 67, 50) + v2_new (snaps 33, 25, 84, 40, 29)
    print("\nAssembling unified multi-redshift v2 dataset...", flush=True)
    v1_meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    v1_npz = np.load(DERIVED_DIR / "pruned_trees.npz")
    common_cols = [
        "snap", "z_obs", "subfind_id", "fof_id", "spatial_block", "is_central",
        "log_mstar", "log_mstar_rad", "log_sfr", "log_ssfr", "f_gas", "f_gas_rad",
        "log_zstar", "log_re_kpc", "color_ub", "color_gr", "color_ri", "color_iz",
        "log_m200", "r_over_r200", "log_rho5", "split", "t50_gyr", "main_leaf_id",
    ]
    v1_meta = v1_meta[common_cols].copy()
    v1_vm = v1_npz["valid_mask"]
    v1_mpb = v1_npz["mpb_features"]
    v1_nm = v1_npz["n_mergers"]
    v1_lmu = v1_npz["merger_log_mu"]
    v1_fg = v1_npz["merger_fgas"]
    pri_fg_broad = np.broadcast_to(v1_mpb[:, :, 1:2], v1_fg.shape)
    v1_fg_pair = compute_pair_fgas_from_components(pri_fg_broad, v1_fg, v1_lmu)
    slot_idx = np.arange(MAX_MERGERS_PER_STEP)
    v1_fg_pair = np.where(v1_nm[:, :, None] > slot_idx, v1_fg_pair, 0.0).astype(np.float32)

    with sqlite3.connect(V2_CACHE_DB) as conn:
        rows = conn.execute("SELECT snap, subfind_id, status, payload_json FROM pruned_trees_v2").fetchall()
    v2_map = {(int(s), int(i)): json.loads(p) for s, i, st, p in rows if st == "ok" and p}

    # Build new-snap metadata & compute density-scaled 3D rho5 per snapshot
    new_meta_parts = []
    v2_vm_l, v2_mpb_l, v2_nm_l, v2_lmu_l, v2_fg_l, v2_fgp_l = [], [], [], [], [], []
    selected_set = set(selected_items)
    for snap in NEW_SNAPS:
        snap_rows = []
        for s_i, sid in selected_items:
            if s_i != snap or (s_i, sid) not in v2_map:
                continue
            d = v2_map[(s_i, sid)]
            obs = d.get("obs", {})
            if not obs or not obs.get("phot_valid", True) or obs.get("log_mstar", 0.0) < 9.5:
                continue
            snap_rows.append((sid, d, obs))
        if not snap_rows:
            continue
        coords = np.array([[o["pos_x"], o["pos_y"], o["pos_z"]] for _, _, o in snap_rows], dtype=np.float64)
        kd = cKDTree(coords, boxsize=BOX_SIZE)
        k_nn = min(6, len(snap_rows))
        dists, _ = kd.query(coords, k=k_nn)
        r5_cmpc = np.maximum(dists[:, -1] / 1000.0 / LITTLE_H, 1e-3)
        # Scale density by pool_count / sample_count to match full-catalog M*>=9.5 number density
        scale_f = max(pool_counts[snap] / max(len(snap_rows), 1), 1.0)
        rho5 = scale_f * (k_nn - 1) / ((4.0 / 3.0) * np.pi * r5_cmpc**3)

        df_rows = []
        for idx_r, (sid, d, o) in enumerate(snap_rows):
            df_rows.append(
                {
                    "snap": int(snap),
                    "z_obs": float(z_map[snap]),
                    "subfind_id": int(sid),
                    "fof_id": int(o["fof_id"]),
                    "spatial_block": int(o["spatial_block"]),
                    "is_central": int(o["is_central"]),
                    "log_mstar": float(o["log_mstar"]),
                    "log_mstar_rad": float(o["log_mstar_rad"]),
                    "log_sfr": float(o["log_sfr"]),
                    "log_ssfr": float(o["log_ssfr"]),
                    "f_gas": float(o["f_gas"]),
                    "f_gas_rad": float(o["f_gas_rad"]),
                    "log_zstar": float(o["log_zstar"]),
                    "log_re_kpc": float(o["log_re_kpc"]),
                    "color_ub": float(o["color_ub"]),
                    "color_gr": float(o["color_gr"]),
                    "color_ri": float(o["color_ri"]),
                    "color_iz": float(o["color_iz"]),
                    "log_m200": float(o["log_m200"]),
                    "r_over_r200": float(o["r_over_r200"]),
                    "log_rho5": float(np.log10(rho5[idx_r])),
                    "t50_gyr": float(d["t50_gyr"]),
                    "main_leaf_id": int(d["main_leaf_id"]),
                }
            )
            v2_vm_l.append(d["valid_mask"])
            v2_mpb_l.append(d["mpb_features"])
            v2_nm_l.append(d["n_mergers"])
            v2_lmu_l.append(d["merger_log_mu"])
            v2_fg_l.append(d["merger_fgas"])
            v2_fgp_l.append(d["merger_fgas_pair"])

        df_s = pd.DataFrame(df_rows)
        df_s["split"] = "unseen_z" if snap in UNSEEN_SNAPS else assign_spatial_split(df_s["spatial_block"], seed=42)
        new_meta_parts.append(df_s[common_cols])

    v2_new_meta = pd.concat(new_meta_parts, ignore_index=True)
    meta_all = pd.concat([v1_meta, v2_new_meta], ignore_index=True)
    meta_all["age_obs_gyr"] = meta_all["snap"].map(age_map).astype(np.float32)

    vm_all = np.concatenate([v1_vm, np.array(v2_vm_l, dtype=bool)], axis=0)
    mpb_all = np.concatenate([v1_mpb, np.array(v2_mpb_l, dtype=np.float32)], axis=0)
    nm_all = np.concatenate([v1_nm, np.array(v2_nm_l, dtype=np.int32)], axis=0)
    lmu_all = np.concatenate([v1_lmu, np.array(v2_lmu_l, dtype=np.float32)], axis=0)
    fg_all = np.concatenate([v1_fg, np.array(v2_fg_l, dtype=np.float32)], axis=0)
    fgp_all = np.concatenate([v1_fg_pair, np.array(v2_fgp_l, dtype=np.float32)], axis=0)

    # Strict cross-snapshot lineage leak check
    train_leaves = set(meta_all.loc[meta_all["split"] == "train", "main_leaf_id"])
    overlap = (meta_all["split"] != "train") & meta_all["main_leaf_id"].isin(train_leaves)
    n_ov = int(overlap.sum())
    if n_ov > 0:
        print(f"  Removing {n_ov} cross-snapshot lineage-overlapping eval galaxies (strictly leak-free).")
        keep = np.where(~overlap.to_numpy())[0]
        meta_all = meta_all.iloc[keep].reset_index(drop=True)
        vm_all = vm_all[keep]
        mpb_all = mpb_all[keep]
        nm_all = nm_all[keep]
        lmu_all = lmu_all[keep]
        fg_all = fg_all[keep]
        fgp_all = fgp_all[keep]

    meta_all.to_parquet(DERIVED_DIR / "v2_multiz_metadata.parquet", index=False)
    np.savez_compressed(
        DERIVED_DIR / "v2_multiz_trees.npz",
        t_grid=T_GRID,
        valid_mask=vm_all,
        mpb_features=mpb_all,
        n_mergers=nm_all,
        merger_log_mu=lmu_all,
        merger_fgas=fg_all,
        merger_fgas_pair=fgp_all,
    )
    print(f"\nSaved v2 multi-z dataset: {len(meta_all):,} galaxies")
    print(meta_all.groupby(["snap", "z_obs", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
