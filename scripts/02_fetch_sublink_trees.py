#!/usr/bin/env python3
"""Fetch SubLink_gal full merger trees for sampled TNG100-1 galaxies and build pruned baryonic trees."""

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

ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = ROOT / "data" / "derived"
CACHE_DB = DERIVED_DIR / "sublink_trees_cache.sqlite"
BASE_URL = "https://www.tng-project.org/api/TNG100-1"

LITTLE_H = 0.6774
Z_SOLAR = 0.0127
T_GRID = np.arange(0.0, 7.01, 0.5, dtype=np.float32)  # 15 steps: 0.0 .. 7.0 Gyr
N_STEPS = len(T_GRID)
MAX_MERGERS_PER_STEP = 2
MIN_MERGER_MU = 0.05
MIN_COSMIC_AGE_GYR = 0.8  # Mask steps earlier than cosmic age 0.8 Gyr (z ~ 6.8)

DB_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()


def get_session(api_key: str) -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"api-key": api_key})
        THREAD_LOCAL.session = sess
    return sess


def init_cache(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pruned_trees (
                snap INTEGER NOT NULL,
                subfind_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT,
                PRIMARY KEY (snap, subfind_id)
            )
            """
        )
        conn.commit()


def load_cached_keys(db_path: Path) -> set[tuple[int, int]]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT snap, subfind_id FROM pruned_trees").fetchall()
    return {(int(r[0]), int(r[1])) for r in rows}


def extract_pruned_tree(
    hdf5_bytes: bytes,
    snap_obs: int,
    snap_age_map: dict[int, float],
) -> dict:
    """Extract MPB trajectory and Rodriguez-Gomez+2015 merger branches on fixed lookback grid."""
    with h5py.File(io.BytesIO(hdf5_bytes), "r") as f:
        sub_ids = f["SubhaloID"][:]
        fp_ids = f["FirstProgenitorID"][:]
        np_ids = f["NextProgenitorID"][:]
        snaps = f["SnapNum"][:]
        mtype = f["SubhaloMassType"][:]  # (N, 6), 1e10 Msun/h
        sfr = f["SubhaloSFR"][:]
        zstar = f["SubhaloStarMetallicity"][:]
        main_leaf_id = int(f["MainLeafProgenitorID"][0])

    id_to_idx = {int(sid): i for i, sid in enumerate(sub_ids)}
    age_obs = snap_age_map[snap_obs]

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
    mpb_tlb = age_obs - mpb_ages  # increasing lookback time from 0.0

    mstar_mpb = np.maximum(mtype[mpb_arr, 4].astype(np.float64) * 1e10 / LITTLE_H, 1e5)
    mgas_mpb = np.maximum(mtype[mpb_arr, 0].astype(np.float64) * 1e10 / LITTLE_H, 0.0)
    sfr_mpb = np.maximum(sfr[mpb_arr].astype(np.float64), 0.0)
    zstar_mpb = np.clip(zstar[mpb_arr].astype(np.float64) / Z_SOLAR, 10**-2.5, 10**1.0)

    mstar_0 = mstar_mpb[0]
    dlog_mstar_mpb = np.clip(np.log10(mstar_mpb / mstar_0), -3.5, 0.5)
    fgas_mpb = mgas_mpb / np.maximum(mgas_mpb + mstar_mpb, 1.0)
    log_ssfr_mpb = np.log10(np.clip(sfr_mpb / mstar_mpb, 1e-13, 1e-7))
    log_zstar_mpb = np.log10(zstar_mpb)

    # Interpolate MPB onto fixed lookback-time grid T_GRID
    max_mpb_tlb = float(mpb_tlb[-1])
    valid_mask = np.zeros(N_STEPS, dtype=bool)
    mpb_features = np.zeros((N_STEPS, 4), dtype=np.float32)

    for k, tk in enumerate(T_GRID):
        cosmic_age_k = age_obs - float(tk)
        if cosmic_age_k < MIN_COSMIC_AGE_GYR:
            continue
        if tk <= max_mpb_tlb + 0.25:
            valid_mask[k] = True
            mpb_features[k, 0] = float(np.interp(tk, mpb_tlb, dlog_mstar_mpb))
            mpb_features[k, 1] = float(np.interp(tk, mpb_tlb, fgas_mpb))
            mpb_features[k, 2] = float(np.interp(tk, mpb_tlb, log_ssfr_mpb))
            mpb_features[k, 3] = float(np.interp(tk, mpb_tlb, log_zstar_mpb))

    # Compute true formation lookback time t50 (when MPB reached 50% of M*(t0))
    # Scan forward from root (tlb=0) backward in time until dlog_mstar <= log10(0.5)
    thresh_50 = np.log10(0.5)
    below = np.where(dlog_mstar_mpb <= thresh_50)[0]
    if len(below) > 0:
        i_hi = int(below[0])
        if i_hi == 0:
            t50_gyr = 0.0
        else:
            i_lo = i_hi - 1
            y0, y1 = dlog_mstar_mpb[i_lo], dlog_mstar_mpb[i_hi]
            t0, t1 = mpb_tlb[i_lo], mpb_tlb[i_hi]
            frac = (thresh_50 - y0) / (y1 - y0) if y1 != y0 else 0.0
            t50_gyr = float(t0 + np.clip(frac, 0.0, 1.0) * (t1 - t0))
    else:
        t50_gyr = float(max_mpb_tlb)

    # 2. Extract Merger Branches along MPB (Rodriguez-Gomez+2015 t_max convention)
    raw_mergers: list[tuple[float, float, float]] = []  # (tlb, mu, fgas_sec)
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
            # Walk secondary's MPB to find t_max (max stellar mass)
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
                snap_tmax = int(snaps[best_idx])
                pri_idx = mpb_snap_to_idx.get(snap_tmax, id_to_idx[fp])
                m_pri = float(mtype[pri_idx, 4])
                if m_pri > 0.0:
                    mu = min(best_mstar, m_pri) / max(best_mstar, m_pri)
                    if mu >= MIN_MERGER_MU:
                        m_sec_gas = max(float(mtype[best_idx, 0]), 0.0)
                        fgas_sec = m_sec_gas / max(m_sec_gas + best_mstar, 1e-12)
                        raw_mergers.append((float(t_merge_lb), float(mu), float(fgas_sec)))

            np_id = int(np_ids[sec_idx])

    # Bin mergers into steps k=1..N_STEPS-1 corresponding to (T_GRID[k-1], T_GRID[k]]
    n_mergers = np.zeros(N_STEPS, dtype=np.int32)
    merger_log_mu = np.zeros((N_STEPS, MAX_MERGERS_PER_STEP), dtype=np.float32)
    merger_fgas = np.zeros((N_STEPS, MAX_MERGERS_PER_STEP), dtype=np.float32)

    for k in range(1, N_STEPS):
        if not valid_mask[k]:
            continue
        lo, hi = float(T_GRID[k - 1]), float(T_GRID[k])
        in_bin = [m for m in raw_mergers if (lo < m[0] <= hi)]
        if in_bin:
            in_bin.sort(key=lambda x: x[1], reverse=True)
            chosen = in_bin[:MAX_MERGERS_PER_STEP]
            n_mergers[k] = len(chosen)
            for m_i, (_, mu, fg) in enumerate(chosen):
                merger_log_mu[k, m_i] = float(np.log10(mu))
                merger_fgas[k, m_i] = float(fg)

    return {
        "main_leaf_id": main_leaf_id,
        "t50_gyr": t50_gyr,
        "valid_mask": valid_mask.tolist(),
        "mpb_features": np.round(mpb_features, 5).tolist(),
        "n_mergers": n_mergers.tolist(),
        "merger_log_mu": np.round(merger_log_mu, 5).tolist(),
        "merger_fgas": np.round(merger_fgas, 5).tolist(),
        "total_raw_mergers": len(raw_mergers),
    }


def fetch_one(
    api_key: str,
    snap: int,
    subfind_id: int,
    snap_age_map: dict[int, float],
) -> tuple[int, int, str, str | None]:
    url = f"{BASE_URL}/snapshots/{snap}/subhalos/{subfind_id}/sublink_gal/full.hdf5"
    sess = get_session(api_key)
    for attempt in range(4):
        try:
            r = sess.get(url, timeout=90)
            if r.status_code == 404:
                return (snap, subfind_id, "not_found", None)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            parsed = extract_pruned_tree(r.content, snap, snap_age_map)
            return (snap, subfind_id, "ok", json.dumps(parsed))
        except Exception as exc:
            if attempt == 3:
                return (snap, subfind_id, f"error:{type(exc).__name__}", None)
            time.sleep(2.0 * (attempt + 1))
    return (snap, subfind_id, "error:retries", None)


def export_dataset(sample: pd.DataFrame, db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT snap, subfind_id, status, payload_json FROM pruned_trees"
        ).fetchall()
    parsed_map = {}
    status_counts: dict[str, int] = {}
    for snap, sid, status, payload in rows:
        status_counts[status] = status_counts.get(status, 0) + 1
        if status == "ok" and payload:
            parsed_map[(int(snap), int(sid))] = json.loads(payload)

    print("Cache status counts:", status_counts)

    keep_rows = []
    valid_masks = []
    mpb_feats = []
    n_mergers = []
    merger_log_mu = []
    merger_fgas = []
    t50_list = []
    leaf_ids = []

    for _, row in sample.iterrows():
        key = (int(row["snap"]), int(row["subfind_id"]))
        if key not in parsed_map:
            continue
        d = parsed_map[key]
        keep_rows.append(row)
        valid_masks.append(d["valid_mask"])
        mpb_feats.append(d["mpb_features"])
        n_mergers.append(d["n_mergers"])
        merger_log_mu.append(d["merger_log_mu"])
        merger_fgas.append(d["merger_fgas"])
        t50_list.append(d["t50_gyr"])
        leaf_ids.append(d["main_leaf_id"])

    meta = pd.DataFrame(keep_rows).reset_index(drop=True)
    meta["t50_gyr"] = np.array(t50_list, dtype=np.float32)
    meta["main_leaf_id"] = np.array(leaf_ids, dtype=np.int64)

    # Lineage leak check across snapshots: if a MainLeafProgenitorID appears in train AND (val/test),
    # move any overlapping val/test galaxy out or report exact count.
    train_leaves = set(meta.loc[meta["split"] == "train", "main_leaf_id"])
    overlap_mask = (meta["split"] != "train") & meta["main_leaf_id"].isin(train_leaves)
    n_overlap = int(overlap_mask.sum())
    if n_overlap > 0:
        print(f"Removing {n_overlap} cross-snapshot lineage-overlapping val/test galaxies for strict leak-free evaluation.")
        keep_idx = np.where(~overlap_mask.to_numpy())[0]
        meta = meta.iloc[keep_idx].reset_index(drop=True)
        valid_masks = [valid_masks[i] for i in keep_idx]
        mpb_feats = [mpb_feats[i] for i in keep_idx]
        n_mergers = [n_mergers[i] for i in keep_idx]
        merger_log_mu = [merger_log_mu[i] for i in keep_idx]
        merger_fgas = [merger_fgas[i] for i in keep_idx]
    else:
        print("Cross-snapshot lineage overlap between train and val/test: 0 (100% leak-free).")

    meta.to_parquet(DERIVED_DIR / "tree_metadata.parquet", index=False)
    np.savez_compressed(
        DERIVED_DIR / "pruned_trees.npz",
        t_grid=T_GRID,
        valid_mask=np.array(valid_masks, dtype=bool),
        mpb_features=np.array(mpb_feats, dtype=np.float32),
        n_mergers=np.array(n_mergers, dtype=np.int32),
        merger_log_mu=np.array(merger_log_mu, dtype=np.float32),
        merger_fgas=np.array(merger_fgas, dtype=np.float32),
    )
    print(f"Exported {len(meta):,} pruned baryonic merger trees to {DERIVED_DIR / 'pruned_trees.npz'}")
    print(meta.groupby(["snap", "split"]).size().unstack(fill_value=0))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-snap", type=int, default=300)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    api_key = os.environ.get("TNG_API_KEY")
    if not api_key:
        raise RuntimeError("TNG_API_KEY is not set.")

    snaps_df = pd.read_csv(DERIVED_DIR / "snapshots.csv")
    snap_age_map = dict(zip(snaps_df["snap"].astype(int), snaps_df["age_gyr"].astype(float)))
    sample_full = pd.read_parquet(DERIVED_DIR / "sample_galaxies.parquet")

    init_cache(CACHE_DB)
    cached = load_cached_keys(CACHE_DB)

    # Select up to max_per_snap per snapshot, prioritizing already-cached galaxies and balanced mass bins
    parts = []
    for snap in sorted(sample_full["snap"].unique(), reverse=True):
        sub = sample_full[sample_full["snap"] == snap].copy()
        sub["_cached"] = [int((int(s), int(i)) in cached) for s, i in zip(sub["snap"], sub["subfind_id"])]
        # Stable stratified pick: keep cached first, then round-robin across mass quartiles
        sub["_mbin"] = pd.qcut(sub["log_mstar"], q=4, labels=False, duplicates="drop")
        sub["_rank_in_bin"] = sub.groupby("_mbin").cumcount()
        sub = sub.sort_values(["_cached", "_rank_in_bin"], ascending=[False, True])
        parts.append(sub.head(args.max_per_snap).drop(columns=["_cached", "_mbin", "_rank_in_bin"]))
    sample = pd.concat(parts, ignore_index=True)

    todo = [
        (int(r.snap), int(r.subfind_id))
        for r in sample.itertuples(index=False)
        if (int(r.snap), int(r.subfind_id)) not in cached
    ]
    print(f"Selected sample: {len(sample):,} ({args.max_per_snap}/snap), already cached: {len(sample)-len(todo):,}, to fetch: {len(todo):,}")

    if todo:
        t_start = time.time()
        done = 0
        batch: list[tuple[int, int, str, str | None]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [
                ex.submit(fetch_one, api_key, snap, sid, snap_age_map)
                for snap, sid in todo
            ]
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                batch.append(res)
                done += 1
                if len(batch) >= 25 or done == len(todo):
                    with DB_LOCK, sqlite3.connect(CACHE_DB) as conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO pruned_trees (snap, subfind_id, status, payload_json) VALUES (?, ?, ?, ?)",
                            batch,
                        )
                        conn.commit()
                    batch.clear()
                    elapsed = time.time() - t_start
                    rate = done / max(elapsed, 1e-3)
                    eta = (len(todo) - done) / max(rate, 1e-3)
                    print(
                        f"  Fetched {done}/{len(todo)} ({rate:.1f}/s, ETA {eta/60:.1f} min)",
                        flush=True,
                    )

    export_dataset(sample, CACHE_DB)


if __name__ == "__main__":
    main()
