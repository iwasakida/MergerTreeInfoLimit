#!/usr/bin/env python3
"""Fetch a stratified 450-galaxy TNG300-1 cross-validation set (observables + SubLink_gal trees)."""

from __future__ import annotations

import concurrent.futures
import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from importlib import import_module

mod02 = import_module("02_fetch_sublink_trees")
extract_pruned_tree = mod02.extract_pruned_tree
T_GRID = mod02.T_GRID

DERIVED_DIR = ROOT / "data" / "derived"
TNG300_CACHE = DERIVED_DIR / "tng300_crossval_cache.sqlite"
BASE_URL = "https://www.tng-project.org/api/TNG300-1"
SNAPS = [99, 67, 50]
LITTLE_H = 0.6774
Z_SOLAR = 0.0127

DB_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()


def get_session(api_key: str) -> requests.Session:
    sess = getattr(THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"api-key": api_key})
        THREAD_LOCAL.session = sess
    return sess


def init_db() -> None:
    TNG300_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(TNG300_CACHE) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tng300_galaxies (
                snap INTEGER NOT NULL,
                subfind_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                obs_json TEXT,
                tree_json TEXT,
                PRIMARY KEY (snap, subfind_id)
            )
            """
        )
        conn.commit()


def query_stratified_ids(api_key: str, snap: int, per_bin: int = 40) -> list[int]:
    """Query TNG300-1 subhalo search API across 4 stellar mass bins."""
    sess = get_session(api_key)
    # TNG API mass_stars is in 1e10 Msun / h
    # log10(M*/Msun) = [9.5, 10.0, 10.5, 11.0, 12.5] -> mass_stars in 1e10/h
    bins_log = [(9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 12.5)]
    picked: list[int] = []
    rng = np.random.default_rng(1000 + snap)
    for lo, hi in bins_log:
        m_lo = (10**lo) * LITTLE_H / 1e10
        m_hi = (10**hi) * LITTLE_H / 1e10
        url = (
            f"{BASE_URL}/snapshots/{snap}/subhalos/"
            f"?mass_stars__gt={m_lo:.6f}&mass_stars__lt={m_hi:.6f}"
            f"&subhaloflag=1&limit=400"
        )
        r = sess.get(url, timeout=60)
        r.raise_for_status()
        results = r.json().get("results", [])
        ids = [int(item["id"]) for item in results]
        if len(ids) > per_bin:
            chosen = rng.choice(ids, size=per_bin, replace=False).tolist()
        else:
            chosen = ids
        picked.extend(chosen)
        print(f"  TNG300-1 snap {snap} bin [{lo}, {hi}): found {len(ids)} (pool<=400), picked {len(chosen)}")
    return picked


def fetch_one_tng300(
    api_key: str,
    snap: int,
    z_obs: float,
    sid: int,
    snap_age_map: dict[int, float],
) -> tuple[int, int, str, str | None, str | None]:
    sess = get_session(api_key)
    sub_url = f"{BASE_URL}/snapshots/{snap}/subhalos/{sid}/"
    tree_url = f"{BASE_URL}/snapshots/{snap}/subhalos/{sid}/sublink_gal/full.hdf5"

    for attempt in range(4):
        try:
            r_sub = sess.get(sub_url, timeout=60)
            if r_sub.status_code == 404:
                return (snap, sid, "not_found_sub", None, None)
            if r_sub.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r_sub.raise_for_status()
            d = r_sub.json()

            mstar = float(d["mass_stars"]) * 1e10 / LITTLE_H
            mgas = float(d["mass_gas"]) * 1e10 / LITTLE_H
            re_kpc = float(d["halfmassrad_stars"]) / LITTLE_H / (1.0 + z_obs)
            zstar = float(d["starmetallicity"])
            sfr_rad = max(float(d["sfrinrad"]), 0.0)
            if mstar < 10**9.5 or re_kpc <= 0 or zstar <= 0 or int(d.get("subhaloflag", 1)) != 1:
                return (snap, sid, "filtered", None, None)

            obs = {
                "snap": snap,
                "z_obs": z_obs,
                "subfind_id": sid,
                "fof_id": int(d["grnr"]),
                "is_central": int(d.get("primary_flag", 0)),
                "log_mstar": float(np.log10(mstar)),
                "log_ssfr": float(np.log10(np.clip(sfr_rad / mstar, 1e-13, 1e-7))),
                "f_gas": float(mgas / max(mgas + mstar, 1.0)),
                "log_zstar": float(np.log10(zstar / Z_SOLAR)),
                "log_re_kpc": float(np.log10(re_kpc)),
                "color_ub": float(d["stellarphotometrics_u"] - d["stellarphotometrics_b"]),
                "color_gr": float(d["stellarphotometrics_g"] - d["stellarphotometrics_r"]),
                "color_ri": float(d["stellarphotometrics_r"] - d["stellarphotometrics_i"]),
                "color_iz": float(d["stellarphotometrics_i"] - d["stellarphotometrics_z"]),
            }
            if not all(np.isfinite(list(obs.values()))):
                return (snap, sid, "nonfinite", None, None)

            r_tree = sess.get(tree_url, timeout=90)
            if r_tree.status_code == 404:
                return (snap, sid, "not_found_tree", None, None)
            if r_tree.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r_tree.raise_for_status()
            parsed = extract_pruned_tree(r_tree.content, snap, snap_age_map)
            return (snap, sid, "ok", json.dumps(obs), json.dumps(parsed))
        except Exception as exc:
            if attempt == 3:
                return (snap, sid, f"error:{type(exc).__name__}", None, None)
            time.sleep(2.0 * (attempt + 1))
    return (snap, sid, "error:retries", None, None)


def export_tng300() -> None:
    with sqlite3.connect(TNG300_CACHE) as conn:
        rows = conn.execute(
            "SELECT snap, subfind_id, status, obs_json, tree_json FROM tng300_galaxies"
        ).fetchall()

    obs_list, vm_list, mpb_list, nm_list, lmu_list, fg_list = [], [], [], [], [], []
    counts: dict[str, int] = {}
    for snap, sid, status, oj, tj in rows:
        counts[status] = counts.get(status, 0) + 1
        if status == "ok" and oj and tj:
            obs = json.loads(oj)
            tr = json.loads(tj)
            obs["t50_gyr"] = float(tr["t50_gyr"])
            obs_list.append(obs)
            vm_list.append(tr["valid_mask"])
            mpb_list.append(tr["mpb_features"])
            nm_list.append(tr["n_mergers"])
            lmu_list.append(tr["merger_log_mu"])
            fg_list.append(tr["merger_fgas"])

    print("TNG300-1 cache status:", counts)
    meta = pd.DataFrame(obs_list)
    meta.to_parquet(DERIVED_DIR / "tng300_metadata.parquet", index=False)
    np.savez_compressed(
        DERIVED_DIR / "tng300_pruned_trees.npz",
        t_grid=T_GRID,
        valid_mask=np.array(vm_list, dtype=bool),
        mpb_features=np.array(mpb_list, dtype=np.float32),
        n_mergers=np.array(nm_list, dtype=np.int32),
        merger_log_mu=np.array(lmu_list, dtype=np.float32),
        merger_fgas=np.array(fg_list, dtype=np.float32),
    )
    print(f"Exported {len(meta):,} TNG300-1 cross-validation galaxies.")
    print(meta.groupby("snap").size())


def main() -> None:
    api_key = os.environ.get("TNG_API_KEY")
    if not api_key:
        raise RuntimeError("TNG_API_KEY is not set.")

    snaps_df = pd.read_csv(DERIVED_DIR / "snapshots.csv")
    snap_age_map = dict(zip(snaps_df["snap"].astype(int), snaps_df["age_gyr"].astype(float)))
    snap_z_map = dict(zip(snaps_df["snap"].astype(int), snaps_df["redshift"].astype(float)))

    init_db()
    with sqlite3.connect(TNG300_CACHE) as conn:
        cached = {(int(r[0]), int(r[1])) for r in conn.execute("SELECT snap, subfind_id FROM tng300_galaxies")}

    todo: list[tuple[int, float, int]] = []
    for snap in SNAPS:
        ids = query_stratified_ids(api_key, snap, per_bin=40)
        for sid in ids:
            if (snap, sid) not in cached:
                todo.append((snap, snap_z_map[snap], sid))

    print(f"TNG300-1 to fetch: {len(todo)} (already cached: {len(cached)})")
    if todo:
        t0 = time.time()
        done = 0
        batch = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [
                ex.submit(fetch_one_tng300, api_key, snap, z, sid, snap_age_map)
                for snap, z, sid in todo
            ]
            for fut in concurrent.futures.as_completed(futs):
                batch.append(fut.result())
                done += 1
                if len(batch) >= 20 or done == len(todo):
                    with DB_LOCK, sqlite3.connect(TNG300_CACHE) as conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO tng300_galaxies (snap, subfind_id, status, obs_json, tree_json) VALUES (?, ?, ?, ?, ?)",
                            batch,
                        )
                        conn.commit()
                    batch.clear()
                    rate = done / max(time.time() - t0, 1e-3)
                    print(f"  TNG300-1 fetched {done}/{len(todo)} ({rate:.1f}/s)", flush=True)

    export_tng300()


if __name__ == "__main__":
    main()
