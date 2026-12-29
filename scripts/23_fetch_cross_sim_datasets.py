#!/usr/bin/env python3
"""Fetch and build zero-shot Cross-Simulation Validation datasets:
  1. CAMELS-SIMBA (CV_0..CV_4): Gizmo MFM + SIMBA AGN jet/radiative feedback
  2. CAMELS-Astrid (CV_0..CV_4): MP-Gadget SPH + Astrid BH/feedback model
  3. Illustris-1 (TNG API): Original Illustris feedback model (includes stellar photometry colors!)
  4. EAGLE SQL adapter (optional, if EAGLE_USER / EAGLE_PASS env vars are set)

Each dataset is converted into the exact same observable + pruned baryonic merger-tree format
(including both-galaxies pair gas fraction f_gas_pair) for strictly zero-shot evaluation of
TNG100-1-trained Tree-GNN models.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import sqlite3
import sys
import threading
import time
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

T_GRID = np.arange(0.0, 7.01, 0.5, dtype=np.float32)
N_STEPS = len(T_GRID)
MAX_MERGERS_PER_STEP = 2
MIN_MERGER_MU = 0.05
MIN_COSMIC_AGE_GYR = 0.50
Z_SOLAR = 0.0127

# CAMELS fiducial CV cosmology (flat LCDM: Omega_m=0.30, Omega_L=0.70, h=0.6711, L=25 cMpc/h)
CAMELS_H0 = 67.11
CAMELS_H = CAMELS_H0 / 100.0
CAMELS_OM = 0.30
CAMELS_OL = 0.70
CAMELS_BOX = 25000.0  # ckpc / h

# CAMELS standard 34 snapshots (snap 0..33) scale factors from Flatiron Utils/times.txt + snap 33 = 1.0
CAMELS_SCALE_FACTORS = np.array(
    [
        0.14285714285714285, 0.16666666666666666, 0.20000000000000001, 0.22222222222222221,
        0.25000000000000000, 0.26224106383075863, 0.27508150223635208, 0.28855066314649669,
        0.30267933149043275, 0.31749979955853558, 0.33304594080913202, 0.34935328728921061,
        0.36645911084598093, 0.38440250831489575, 0.40322449087884116, 0.42296807780273343,
        0.44367839475775949, 0.46540277695999255, 0.48819087735911099, 0.51209478012449861,
        0.53716911968810777, 0.56347120561616593, 0.59106115359513400, 0.62000202283129346,
        0.65035996017800268, 0.68220435132003698, 0.71560797936055653, 0.75064719117316747,
        0.78740207189928924, 0.82595662798965230, 0.86639897920829023, 0.90882156003786141,
        0.95332133094663396, 1.00000000000000000,
    ],
    dtype=np.float64,
)

# Target CAMELS snapshots covering z ~ 0.0, 0.54, 1.05, 1.48, 2.00
CAMELS_TARGET_SNAPS = [33, 24, 18, 14, 10]


def cosmic_age_gyr(z: float, h0: float, om: float, ol: float) -> float:
    t_h = 977.7922216731282 / h0
    val, _ = quad(lambda zp: 1.0 / ((1.0 + zp) * np.sqrt(om * (1.0 + zp) ** 3 + ol)), z, np.inf, epsabs=1e-10, epsrel=1e-10)
    return float(t_h * val)


def download_url(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  [cached] {dest.name}", flush=True)
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [fetch]  {url}", flush=True)
    try:
        with requests.get(url, stream=True, timeout=180) as r:
            if r.status_code != 200:
                print(f"  [skip]   HTTP {r.status_code} for {url}", flush=True)
                return False
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dest)
        return True
    except Exception as exc:
        print(f"  [error]  {url}: {exc}", flush=True)
        if tmp.exists():
            tmp.unlink()
        return False


def extract_camels_suite(suite_name: str, cv_ids: list[int]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Download and extract pruned baryonic merger trees from CAMELS SubLink_gal tree_extended.hdf5."""
    raw_suite_dir = RAW_DIR / f"camels_{suite_name.lower()}"
    snap_z = {s: float(1.0 / a - 1.0) for s, a in enumerate(CAMELS_SCALE_FACTORS)}
    snap_age = {s: cosmic_age_gyr(snap_z[s], CAMELS_H0, CAMELS_OM, CAMELS_OL) for s in snap_z}

    meta_rows = []
    vm_list, mpb_list, nm_list, lmu_list, fg_list, fgp_list = [], [], [], [], [], []

    for cv in cv_ids:
        url = f"https://users.flatironinstitute.org/~camels/SubLink_gal/{suite_name}/CV/CV_{cv}/tree_extended.hdf5"
        dest = raw_suite_dir / f"CV_{cv}_tree_extended.hdf5"
        if not download_url(url, dest):
            continue

        print(f"  Parsing {suite_name} CV_{cv}...", flush=True)
        with h5py.File(dest, "r") as f:
            sub_ids = f["SubhaloID"][:]
            fp_ids = f["FirstProgenitorID"][:]
            np_ids = f["NextProgenitorID"][:]
            snaps = f["SnapNum"][:]
            mtype = f["SubhaloMassType"][:]
            sfr = f["SubhaloSFR"][:]
            sfr_rad = f["SubhaloSFRinRad"][:]
            zstar = f["SubhaloStarMetallicity"][:]
            rhalf = f["SubhaloHalfmassRadType"][:]
            pos = f["SubhaloPos"][:]
            grnr = f["SubhaloGrNr"][:]
            g_first = f["GroupFirstSub"][:]
            g_m200 = f["Group_M_Crit200"][:]
            g_r200 = f["Group_R_Crit200"][:]
            g_pos = f["GroupPos"][:]
            subfind_id = f["SubfindID"][:]
            main_leaf = f["MainLeafProgenitorID"][:]

        # Fast ID -> index map (SubhaloID in SubLink is contiguous or sorted; build dict only for fast lookup)
        # Note: in tree_extended.hdf5, SubhaloID is typically 0..N-1 or arbitrary int64
        if np.array_equal(sub_ids, np.arange(len(sub_ids), dtype=sub_ids.dtype)):
            id_is_index = True
            id_to_idx = None
        else:
            id_is_index = False
            id_to_idx = {int(sid): i for i, sid in enumerate(sub_ids)}

        def lookup(sid: int) -> int | None:
            if sid < 0:
                return None
            if id_is_index:
                return sid if sid < len(sub_ids) else None
            return id_to_idx.get(sid)

        for target_snap in CAMELS_TARGET_SNAPS:
            z_obs = snap_z[target_snap]
            age_obs = snap_age[target_snap]
            mstar_all = mtype[:, 4].astype(np.float64) * 1e10 / CAMELS_H
            re_all = rhalf[:, 4].astype(np.float64) / CAMELS_H / (1.0 + z_obs)

            sel_mask = (
                (snaps == target_snap)
                & (mstar_all >= 10**9.5)
                & (re_all > 0)
                & (zstar > 0)
            )
            sel_indices = np.where(sel_mask)[0]
            if len(sel_indices) < 10:
                continue

            # 3D 5th-nearest-neighbor density in periodic 25 cMpc/h box
            pos_sel = np.mod(pos[sel_indices].astype(np.float64), CAMELS_BOX)
            k_nn = min(6, len(sel_indices))
            tree_kd = cKDTree(pos_sel, boxsize=CAMELS_BOX)
            dists, _ = tree_kd.query(pos_sel, k=k_nn)
            r5_cmpc = np.maximum(dists[:, -1] / 1000.0 / CAMELS_H, 1e-3)
            rho5_arr = (k_nn - 1) / ((4.0 / 3.0) * np.pi * r5_cmpc**3)

            for local_i, root_idx in enumerate(sel_indices):
                # Walk MPB
                mpb_indices: list[int] = []
                mpb_snap_to_idx: dict[int, int] = {}
                cur: int | None = int(root_idx)
                while cur is not None:
                    mpb_indices.append(cur)
                    mpb_snap_to_idx[int(snaps[cur])] = cur
                    cur = lookup(int(fp_ids[cur]))

                if len(mpb_indices) < 2:
                    continue

                mpb_arr = np.array(mpb_indices, dtype=np.int64)
                mpb_ages = np.array([snap_age[int(s)] for s in snaps[mpb_arr]], dtype=np.float64)
                mpb_tlb = age_obs - mpb_ages

                mstar_mpb = np.maximum(mtype[mpb_arr, 4].astype(np.float64) * 1e10 / CAMELS_H, 1e5)
                mgas_mpb = np.maximum(mtype[mpb_arr, 0].astype(np.float64) * 1e10 / CAMELS_H, 0.0)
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
                    if tk <= max_mpb_tlb + 0.35:
                        valid_mask[k] = True
                        mpb_features[k, 0] = float(np.interp(tk, mpb_tlb, dlog_mstar_mpb))
                        mpb_features[k, 1] = float(np.interp(tk, mpb_tlb, fgas_mpb))
                        mpb_features[k, 2] = float(np.interp(tk, mpb_tlb, log_ssfr_mpb))
                        mpb_features[k, 3] = float(np.interp(tk, mpb_tlb, log_zstar_mpb))

                # True t50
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

                # Extract merger branches (Rodriguez-Gomez+2015 t_max + exact pair f_gas)
                raw_mergers: list[tuple[float, float, float, float]] = []
                for idx in mpb_indices:
                    fp_idx = lookup(int(fp_ids[idx]))
                    if fp_idx is None:
                        continue
                    t_merge_lb = age_obs - snap_age[int(snaps[idx])]
                    if t_merge_lb <= 0.0 or t_merge_lb > float(T_GRID[-1]):
                        continue
                    sec_idx = lookup(int(np_ids[fp_idx]))
                    while sec_idx is not None:
                        best_idx = sec_idx
                        best_mstar = float(mtype[sec_idx, 4])
                        walk: int | None = sec_idx
                        steps_walked = 0
                        while walk is not None and steps_walked < 25:
                            mc = float(mtype[walk, 4])
                            if mc > best_mstar:
                                best_mstar = mc
                                best_idx = walk
                            walk = lookup(int(fp_ids[walk]))
                            steps_walked += 1

                        if best_mstar > 0.0:
                            pri_idx = mpb_snap_to_idx.get(int(snaps[best_idx]), fp_idx)
                            m_pri = float(mtype[pri_idx, 4])
                            if m_pri > 0.0:
                                mu = min(best_mstar, m_pri) / max(best_mstar, m_pri)
                                if mu >= MIN_MERGER_MU:
                                    m_sec_gas = max(float(mtype[best_idx, 0]), 0.0)
                                    m_pri_gas = max(float(mtype[pri_idx, 0]), 0.0)
                                    fg_s = m_sec_gas / max(m_sec_gas + best_mstar, 1e-12)
                                    fg_p = (m_pri_gas + m_sec_gas) / max(
                                        m_pri_gas + m_sec_gas + m_pri + best_mstar, 1e-12
                                    )
                                    raw_mergers.append((float(t_merge_lb), float(mu), float(fg_s), float(fg_p)))
                        sec_idx = lookup(int(np_ids[sec_idx]))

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

                # Observables at observation epoch
                mstar_obs = mstar_all[root_idx]
                mgas_obs = max(float(mtype[root_idx, 0]) * 1e10 / CAMELS_H, 0.0)
                sfr_obs = max(float(sfr_rad[root_idx]), 0.0)
                ssfr_obs = float(np.clip(sfr_obs / mstar_obs, 1e-13, 1e-7))
                fgas_obs = mgas_obs / max(mgas_obs + mstar_obs, 1.0)
                is_central = int(int(g_first[root_idx]) == int(subfind_id[root_idx]))
                m200_obs = max(float(g_m200[root_idx]) * 1e10 / CAMELS_H, 1e8)
                r200_obs = max(float(g_r200[root_idx]), 1e-3)
                dpos = pos_sel[local_i] - np.mod(g_pos[root_idx].astype(np.float64), CAMELS_BOX)
                dpos -= CAMELS_BOX * np.round(dpos / CAMELS_BOX)
                r_over_r200 = 0.0 if is_central == 1 else float(np.clip(np.linalg.norm(dpos) / r200_obs, 0.0, 5.0))

                meta_rows.append(
                    {
                        "sim": f"CAMELS-{suite_name}",
                        "cv_box": f"CV_{cv}",
                        "snap": int(target_snap),
                        "z_obs": float(z_obs),
                        "age_obs_gyr": float(age_obs),
                        "subfind_id": int(subfind_id[root_idx]),
                        "is_central": is_central,
                        "log_mstar": float(np.log10(mstar_obs)),
                        "log_ssfr": float(np.log10(ssfr_obs)),
                        "f_gas": float(fgas_obs),
                        "log_zstar": float(np.log10(max(float(zstar[root_idx]) / Z_SOLAR, 10**-2.5))),
                        "log_re_kpc": float(np.log10(re_all[root_idx])),
                        "log_m200": float(np.log10(m200_obs)),
                        "r_over_r200": r_over_r200,
                        "log_rho5": float(np.log10(rho5_arr[local_i])),
                        "t50_gyr": float(t50_gyr),
                        "main_leaf_id": int(main_leaf[root_idx]),
                    }
                )
                vm_list.append(valid_mask)
                mpb_list.append(mpb_features)
                nm_list.append(n_mergers)
                lmu_list.append(merger_log_mu)
                fg_list.append(merger_fgas)
                fgp_list.append(merger_fgas_pair)

    meta_df = pd.DataFrame(meta_rows)
    trees = {
        "t_grid": T_GRID,
        "valid_mask": np.array(vm_list, dtype=bool),
        "mpb_features": np.array(mpb_list, dtype=np.float32),
        "n_mergers": np.array(nm_list, dtype=np.int32),
        "merger_log_mu": np.array(lmu_list, dtype=np.float32),
        "merger_fgas": np.array(fg_list, dtype=np.float32),
        "merger_fgas_pair": np.array(fgp_list, dtype=np.float32),
    }
    return meta_df, trees


def fetch_illustris1(target_per_snap: int = 120, workers: int = 16) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fetch Illustris-1 (original Illustris physics model, WITH colors) via TNG API."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    mod22 = import_module("22_fetch_multiz_tng100")

    api_key = mod22.load_tng_api_key()
    base_url = "https://www.tng-project.org/api/Illustris-1"
    sess = requests.Session()
    sess.headers.update({"api-key": api_key})

    # Illustris-1 WMAP-9 cosmology: h=0.704, Om=0.2726, Ol=0.7274, L=75 cMpc/h
    il_h0, il_om, il_ol = 70.4, 0.2726, 0.7274
    il_h = il_h0 / 100.0
    il_box = 75000.0

    r = sess.get(f"{base_url}/snapshots/", timeout=30)
    r.raise_for_status()
    snaps_json = r.json()
    snap_z = {int(s["number"]): float(s["redshift"]) for s in snaps_json}
    snap_age = {s: cosmic_age_gyr(z, il_h0, il_om, il_ol) for s, z in snap_z.items()}

    # Illustris-1 snaps matching z ~ 0.0 (135), 0.5 (103), 1.0 (85), 2.0 (68)
    il_snaps = [135, 103, 85, 68]
    cache_db = DERIVED_DIR / "illustris1_crossval_cache.sqlite"
    with sqlite3.connect(cache_db) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS il1_trees (snap INTEGER, subfind_id INTEGER, status TEXT, payload_json TEXT, PRIMARY KEY (snap, subfind_id))"
        )
        conn.commit()
        cached = {(int(a), int(b)) for a, b in conn.execute("SELECT snap, subfind_id FROM il1_trees").fetchall()}

    # Sample galaxies directly via API subhalo search endpoint (fast, no huge groupcat download needed!)
    rng = np.random.default_rng(123)
    sample_rows = []
    for snap in il_snaps:
        z_obs = snap_z[snap]
        age_obs = snap_age[snap]
        # Query top subhalos sorted by stellar mass across mass bins using TNG REST API
        min_mstar_code = (10**9.5) * il_h / 1e10
        url = f"{base_url}/snapshots/{snap}/subhalos/?mass_stars__gt={min_mstar_code:.4f}&limit=1000&order_by=-mass_stars"
        resp = sess.get(url, timeout=60)
        resp.raise_for_status()
        results = resp.json()["results"]
        if len(results) > target_per_snap:
            # Stratified pick across rank order (mass)
            pick_idx = np.linspace(0, len(results) - 1, target_per_snap, dtype=int)
            picked = [results[i] for i in pick_idx]
        else:
            picked = results
        for item in picked:
            sample_rows.append({"snap": snap, "z_obs": z_obs, "age_obs_gyr": age_obs, "subfind_id": int(item["id"])})

    todo = [(r["snap"], r["subfind_id"]) for r in sample_rows if (r["snap"], r["subfind_id"]) not in cached]
    print(f"Illustris-1 selected: {len(sample_rows)}, cached: {len(sample_rows)-len(todo)}, to fetch: {len(todo)}", flush=True)

    tl = threading.local()
    lock = threading.Lock()

    def _get_sess() -> requests.Session:
        s = getattr(tl, "s", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"api-key": api_key})
            tl.s = s
        return s

    def _fetch_il1(snap: int, sid: int) -> tuple[int, int, str, str | None]:
        s = _get_sess()
        for attempt in range(3):
            try:
                r_meta = s.get(f"{base_url}/snapshots/{snap}/subhalos/{sid}/", timeout=60)
                if r_meta.status_code == 404:
                    return (snap, sid, "not_found", None)
                r_meta.raise_for_status()
                j = r_meta.json()

                r_tree = s.get(f"{base_url}/snapshots/{snap}/subhalos/{sid}/sublink_gal/full.hdf5", timeout=90)
                if r_tree.status_code == 404:
                    return (snap, sid, "not_found", None)
                r_tree.raise_for_status()

                # Parse tree using Illustris-1 h and snap_age
                parsed = mod22.extract_pruned_tree_v2(r_tree.content, snap, snap_age)
                # Store observables from API JSON
                z_obs = snap_z[snap]
                mstar = max(float(j.get("mass_stars", 0.0)) * 1e10 / il_h, 1e5)
                mgas = max(float(j.get("mass_gas", 0.0)) * 1e10 / il_h, 0.0)
                sfr_val = max(float(j.get("sfrinrad", j.get("sfr", 0.0))), 0.0)
                re_kpc = max(float(j.get("halfmassrad_stars", 1.0)) / il_h / (1.0 + z_obs), 0.05)
                zstar_val = max(float(j.get("starmetallicity", 0.0127)), 1e-5)
                parsed["obs"] = {
                    "is_central": int(j.get("primary_flag", 0)),
                    "log_mstar": float(np.log10(mstar)),
                    "log_ssfr": float(np.log10(np.clip(sfr_val / mstar, 1e-13, 1e-7))),
                    "f_gas": float(mgas / max(mgas + mstar, 1.0)),
                    "log_zstar": float(np.log10(zstar_val / Z_SOLAR)),
                    "log_re_kpc": float(np.log10(re_kpc)),
                    "color_ub": float(j.get("stellarphotometrics_u", 0.0) - j.get("stellarphotometrics_b", 0.0)),
                    "color_gr": float(j.get("stellarphotometrics_g", 0.0) - j.get("stellarphotometrics_r", 0.0)),
                    "color_ri": float(j.get("stellarphotometrics_r", 0.0) - j.get("stellarphotometrics_i", 0.0)),
                }
                return (snap, sid, "ok", json.dumps(parsed))
            except Exception as exc:
                if attempt == 2:
                    return (snap, sid, f"error:{type(exc).__name__}", None)
                time.sleep(1.5 * (attempt + 1))
        return (snap, sid, "error", None)

    if todo:
        batch = []
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_il1, snap, sid) for snap, sid in todo]
            for fut in concurrent.futures.as_completed(futs):
                batch.append(fut.result())
                done += 1
                if len(batch) >= 20 or done == len(todo):
                    with lock, sqlite3.connect(cache_db) as conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO il1_trees (snap, subfind_id, status, payload_json) VALUES (?, ?, ?, ?)",
                            batch,
                        )
                        conn.commit()
                    batch.clear()
                    print(f"  Illustris-1 fetched {done}/{len(todo)}", flush=True)

    with sqlite3.connect(cache_db) as conn:
        rows = conn.execute("SELECT snap, subfind_id, status, payload_json FROM il1_trees").fetchall()
    parsed_map = {(int(s), int(i)): json.loads(p) for s, i, st, p in rows if st == "ok" and p}

    meta_rows = []
    vm_l, mpb_l, nm_l, lmu_l, fg_l, fgp_l = [], [], [], [], [], []
    for r_in in sample_rows:
        key = (r_in["snap"], r_in["subfind_id"])
        if key not in parsed_map:
            continue
        d = parsed_map[key]
        obs = d["obs"]
        if obs["log_mstar"] < 9.5:
            continue
        meta_rows.append(
            {
                "sim": "Illustris-1",
                "snap": r_in["snap"],
                "z_obs": r_in["z_obs"],
                "age_obs_gyr": r_in["age_obs_gyr"],
                "subfind_id": r_in["subfind_id"],
                "t50_gyr": d["t50_gyr"],
                **obs,
            }
        )
        vm_l.append(d["valid_mask"])
        mpb_l.append(d["mpb_features"])
        nm_l.append(d["n_mergers"])
        lmu_l.append(d["merger_log_mu"])
        fg_l.append(d["merger_fgas"])
        fgp_l.append(d["merger_fgas_pair"])

    return pd.DataFrame(meta_rows), {
        "t_grid": T_GRID,
        "valid_mask": np.array(vm_l, dtype=bool),
        "mpb_features": np.array(mpb_l, dtype=np.float32),
        "n_mergers": np.array(nm_l, dtype=np.int32),
        "merger_log_mu": np.array(lmu_l, dtype=np.float32),
        "merger_fgas": np.array(fg_l, dtype=np.float32),
        "merger_fgas_pair": np.array(fgp_l, dtype=np.float32),
    }


def main() -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. CAMELS-SIMBA (4 independent CV boxes -> ~2,500-3,500 galaxies across z=0..2)
    print("=== 1. Building CAMELS-SIMBA cross-simulation dataset ===", flush=True)
    simba_meta, simba_trees = extract_camels_suite("SIMBA", cv_ids=[0, 1, 2, 3])
    simba_meta.to_parquet(DERIVED_DIR / "cross_simba_metadata.parquet", index=False)
    np.savez_compressed(DERIVED_DIR / "cross_simba_trees.npz", **simba_trees)
    print(f"Saved CAMELS-SIMBA: {len(simba_meta):,} galaxies")
    print(simba_meta.groupby("snap")["z_obs"].agg(["count", "mean"]).to_string(), flush=True)

    # 2. CAMELS-Astrid (4 independent CV boxes -> completely different SPH + feedback model)
    print("\n=== 2. Building CAMELS-Astrid cross-simulation dataset ===", flush=True)
    astrid_meta, astrid_trees = extract_camels_suite("Astrid", cv_ids=[0, 1, 2, 3])
    astrid_meta.to_parquet(DERIVED_DIR / "cross_astrid_metadata.parquet", index=False)
    np.savez_compressed(DERIVED_DIR / "cross_astrid_trees.npz", **astrid_trees)
    print(f"Saved CAMELS-Astrid: {len(astrid_meta):,} galaxies")
    print(astrid_meta.groupby("snap")["z_obs"].agg(["count", "mean"]).to_string(), flush=True)

    # 3. Illustris-1 (original Illustris physics model, WITH optical colors!)
    print("\n=== 3. Building Illustris-1 cross-simulation dataset ===", flush=True)
    il1_meta, il1_trees = fetch_illustris1(target_per_snap=120, workers=16)
    il1_meta.to_parquet(DERIVED_DIR / "cross_illustris1_metadata.parquet", index=False)
    np.savez_compressed(DERIVED_DIR / "cross_illustris1_trees.npz", **il1_trees)
    print(f"Saved Illustris-1: {len(il1_meta):,} galaxies")
    print(il1_meta.groupby("snap")["z_obs"].agg(["count", "mean"]).to_string(), flush=True)


if __name__ == "__main__":
    main()
