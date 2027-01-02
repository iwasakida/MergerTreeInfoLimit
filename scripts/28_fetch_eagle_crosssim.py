#!/usr/bin/env python3
"""Fetch and build zero-shot Cross-Simulation Validation dataset for EAGLE (RefL0100N1504).

Uses the official VirgoDB EAGLE SQL service (https://virgodb.cosma.dur.ac.uk:8443/Eagle/)
with credentials from environment variables (EAGLE_USER, EAGLE_PASS) or `.env.eagle`.

Converts EAGLE D-Trees merger histories + SubHalo/FOF/Magnitudes observables into the
exact same pruned baryonic merger-tree format (including both-galaxies pair gas fraction
f_gas_pair and Rodriguez-Gomez+2015 t_max merger mass ratios) as TNG100-1, CAMELS-SIMBA,
CAMELS-Astrid, and Illustris-1.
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

import numpy as np
import pandas as pd
import requests
from scipy.integrate import quad
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = ROOT / "data" / "derived"

T_GRID = np.arange(0.0, 7.01, 0.5, dtype=np.float32)
N_STEPS = len(T_GRID)
MAX_MERGERS_PER_STEP = 2
MIN_MERGER_MU = 0.05
MIN_COSMIC_AGE_GYR = 0.50
Z_SOLAR = 0.0127

# EAGLE RefL0100N1504 Planck-2013 cosmology (Schaye et al. 2015)
EAGLE_H0 = 67.77
EAGLE_OM = 0.307
EAGLE_OL = 0.693
EAGLE_BOX_CMPC = 100.0  # comoving Mpc

# Target snapshots matching z ~ 0.00, 0.50, 1.00, 1.49, 2.01
EAGLE_TARGET_SNAPS = [28, 23, 19, 17, 15]
TARGET_PER_SNAP = 240  # 1,200 galaxies total (matching CAMELS-SIMBA evaluation cap)


def load_eagle_credentials() -> tuple[str, str, str]:
    user = os.environ.get("EAGLE_USER")
    pw = os.environ.get("EAGLE_PASS")
    url = os.environ.get("EAGLE_URL", "https://virgodb.cosma.dur.ac.uk:8443/Eagle/")
    env_file = ROOT / ".env.eagle"
    if (not user or not pw) and env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if k == "EAGLE_USER" and not user:
                user = v
            elif k == "EAGLE_PASS" and not pw:
                pw = v
            elif k == "EAGLE_URL":
                url = v
    if not user or not pw:
        raise RuntimeError("Missing EAGLE credentials. Set EAGLE_USER/EAGLE_PASS or create .env.eagle.")
    return user, pw, url


def cosmic_age_gyr(z: float, h0: float = EAGLE_H0, om: float = EAGLE_OM, ol: float = EAGLE_OL) -> float:
    t_h = 977.7922216731282 / h0
    val, _ = quad(
        lambda zp: 1.0 / ((1.0 + zp) * np.sqrt(om * (1.0 + zp) ** 3 + ol)),
        z,
        np.inf,
        epsabs=1e-10,
        epsrel=1e-10,
    )
    return float(t_h * val)


def run_sql_csv(sess: requests.Session, url: str, sql: str, timeout: int = 180) -> pd.DataFrame:
    for attempt in range(4):
        try:
            r = sess.post(url, data={"action": "doQuery", "SQL": sql, "dataformat": "csv"}, timeout=timeout)
            r.raise_for_status()
            lines = [ln for ln in r.text.splitlines() if ln and not ln.startswith("#")]
            if not lines:
                return pd.DataFrame()
            if lines[0].startswith("ERROR") or "#ERROR" in r.text[:200]:
                raise RuntimeError(f"EAGLE SQL error: {r.text[:300]}")
            return pd.read_csv(io.StringIO("\n".join(lines)))
        except Exception as exc:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    return pd.DataFrame()


def extract_eagle_tree(
    root_row: dict,
    nodes_df: pd.DataFrame,
    snap_age: dict[int, float],
) -> dict | None:
    """Convert EAGLE D-Trees progenitor table for one root galaxy into pruned v2 format."""
    gid_root = int(root_row["GalaxyID"])
    topleaf_root = int(root_row["TopLeafID"])
    snap_root = int(root_row["snap"])
    age_obs = float(snap_age[snap_root])

    if nodes_df.empty:
        return None

    # Map GalaxyID -> row index in numpy arrays
    gids = nodes_df["GalaxyID"].to_numpy(dtype=np.int64)
    descs = nodes_df["DescendantID"].to_numpy(dtype=np.int64)
    topleafs = nodes_df["TopLeafID"].to_numpy(dtype=np.int64)
    snaps = nodes_df["SnapNum"].to_numpy(dtype=np.int32)
    mstar = np.maximum(nodes_df["MassType_Star"].to_numpy(dtype=np.float64), 0.0)
    mgas = np.maximum(nodes_df["MassType_Gas"].to_numpy(dtype=np.float64), 0.0)
    sfr = np.maximum(nodes_df["StarFormationRate"].to_numpy(dtype=np.float64), 0.0)
    zstar = nodes_df["Stars_Metallicity"].to_numpy(dtype=np.float64)

    gid_to_idx = {int(g): i for i, g in enumerate(gids)}
    if gid_root not in gid_to_idx:
        return None

    # Main Progenitor Branch: GalaxyID in [gid_root, topleaf_root]
    mpb_mask = (gids >= gid_root) & (gids <= topleaf_root)
    mpb_indices = np.where(mpb_mask)[0]
    if len(mpb_indices) < 2:
        return None

    # Order MPB from observation snapshot backwards in time (SnapNum descending)
    order = np.argsort(-snaps[mpb_indices])
    mpb_arr = mpb_indices[order]
    mpb_set = set(int(gids[i]) for i in mpb_arr)
    mpb_snap_to_idx = {int(snaps[i]): int(i) for i in mpb_arr}

    mpb_ages = np.array([snap_age[int(s)] for s in snaps[mpb_arr]], dtype=np.float64)
    mpb_tlb = age_obs - mpb_ages

    mstar_mpb = np.maximum(mstar[mpb_arr], 1e5)
    mgas_mpb = np.maximum(mgas[mpb_arr], 0.0)
    sfr_mpb = np.maximum(sfr[mpb_arr], 0.0)
    zstar_mpb = np.clip(zstar[mpb_arr] / Z_SOLAR, 10**-2.5, 10**1.0)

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

    # Build descendant -> list of progenitor indices
    desc_to_progs: dict[int, list[int]] = {}
    for i in range(len(gids)):
        d_id = int(descs[i])
        g_id = int(gids[i])
        if d_id != g_id:
            desc_to_progs.setdefault(d_id, []).append(i)

    # Extract merger branches onto MPB (Rodriguez-Gomez+2015 t_max + exact pair f_gas)
    raw_mergers: list[tuple[float, float, float, float]] = []
    for pos_in_mpb, mpb_i in enumerate(mpb_arr):
        mpb_gid = int(gids[mpb_i])
        t_merge_lb = age_obs - snap_age[int(snaps[mpb_i])]
        if t_merge_lb <= 0.0 or t_merge_lb > float(T_GRID[-1]):
            continue
        progs = desc_to_progs.get(mpb_gid, [])
        if not progs:
            continue
        # Fallback primary progenitor = next node along MPB
        fallback_pri_idx = int(mpb_arr[pos_in_mpb + 1]) if pos_in_mpb + 1 < len(mpb_arr) else int(mpb_i)

        for p_idx in progs:
            p_gid = int(gids[p_idx])
            if p_gid in mpb_set:
                continue  # this is the main progenitor, not a secondary merger
            # Walk secondary's own main progenitor branch: GalaxyID in [p_gid, topleafs[p_idx]]
            sec_tl = int(topleafs[p_idx])
            sec_branch = np.where((gids >= p_gid) & (gids <= sec_tl))[0]
            if len(sec_branch) == 0:
                sec_branch = np.array([p_idx], dtype=np.int64)
            # Restrict to at most 25 steps backwards from p_idx
            sec_order = np.argsort(-snaps[sec_branch])[:25]
            sec_branch = sec_branch[sec_order]

            best_local = int(np.argmax(mstar[sec_branch]))
            best_idx = int(sec_branch[best_local])
            best_mstar = float(mstar[best_idx])
            if best_mstar <= 0.0:
                continue

            pri_idx = mpb_snap_to_idx.get(int(snaps[best_idx]), fallback_pri_idx)
            m_pri = float(mstar[pri_idx])
            if m_pri <= 0.0:
                continue
            mu = min(best_mstar, m_pri) / max(best_mstar, m_pri)
            if mu >= MIN_MERGER_MU:
                m_sec_gas = max(float(mgas[best_idx]), 0.0)
                m_pri_gas = max(float(mgas[pri_idx]), 0.0)
                fg_s = m_sec_gas / max(m_sec_gas + best_mstar, 1e-12)
                fg_p = (m_pri_gas + m_sec_gas) / max(
                    m_pri_gas + m_sec_gas + m_pri + best_mstar, 1e-12
                )
                raw_mergers.append((float(t_merge_lb), float(mu), float(fg_s), float(fg_p)))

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
        "t50_gyr": float(t50_gyr),
        "valid_mask": valid_mask.tolist(),
        "mpb_features": mpb_features.tolist(),
        "n_mergers": n_mergers.tolist(),
        "merger_log_mu": merger_log_mu.tolist(),
        "merger_fgas": merger_fgas.tolist(),
        "merger_fgas_pair": merger_fgas_pair.tolist(),
    }


def main() -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    user, pw, url = load_eagle_credentials()
    sess = requests.Session()
    sess.auth = (user, pw)

    print("=== 1. Fetching EAGLE RefL0100N1504 snapshot redshifts ===", flush=True)
    df_snaps = run_sql_csv(
        sess, url, "SELECT DISTINCT SnapNum, Redshift FROM RefL0100N1504_SubHalo ORDER BY SnapNum DESC"
    )
    snap_z = {int(r["SnapNum"]): float(r["Redshift"]) for _, r in df_snaps.iterrows()}
    snap_age = {s: cosmic_age_gyr(z) for s, z in snap_z.items()}
    print(f"Loaded {len(snap_z)} EAGLE snapshots (z=0 age={snap_age[28]:.3f} Gyr)", flush=True)

    print("\n=== 2. Querying EAGLE target snapshot catalogs & computing 3D environment ===", flush=True)
    rng = np.random.default_rng(42)
    selected_rows: list[dict] = []
    seen_topleafs: set[int] = set()

    for snap in EAGLE_TARGET_SNAPS:
        z_obs = snap_z[snap]
        age_obs = snap_age[snap]
        sql = f"""
        SELECT
            SH.GalaxyID, SH.LastProgID, SH.TopLeafID, SH.SnapNum,
            SH.SubGroupNumber,
            SH.CentreOfPotential_x, SH.CentreOfPotential_y, SH.CentreOfPotential_z,
            SH.MassType_Star, SH.MassType_Gas, SH.StarFormationRate,
            SH.Stars_Metallicity, SH.HalfMassRad_Star,
            FOF.Group_M_Crit200, FOF.Group_R_Crit200,
            FOF.GroupCentreOfPotential_x, FOF.GroupCentreOfPotential_y, FOF.GroupCentreOfPotential_z,
            MAG.u_nodust, MAG.g_nodust, MAG.r_nodust, MAG.i_nodust
        FROM RefL0100N1504_SubHalo AS SH
        INNER JOIN RefL0100N1504_FOF AS FOF ON SH.GroupID = FOF.GroupID
        LEFT OUTER JOIN RefL0100N1504_Magnitudes AS MAG ON SH.GalaxyID = MAG.GalaxyID
        WHERE SH.SnapNum = {snap}
          AND SH.MassType_Star >= 3.16227766e9
          AND SH.HalfMassRad_Star > 0
          AND SH.Stars_Metallicity > 0
        """
        df_cat = run_sql_csv(sess, url, sql)
        print(f"  Snap {snap} (z={z_obs:.3f}): {len(df_cat):,} galaxies with log M* >= 9.5", flush=True)

        # 3D 5th-nearest-neighbor density in periodic 100 cMpc box
        pos_cmpc = np.mod(
            df_cat[["CentreOfPotential_x", "CentreOfPotential_y", "CentreOfPotential_z"]].to_numpy(dtype=np.float64),
            EAGLE_BOX_CMPC,
        )
        k_nn = min(6, len(df_cat))
        tree_kd = cKDTree(pos_cmpc, boxsize=EAGLE_BOX_CMPC)
        dists, _ = tree_kd.query(pos_cmpc, k=k_nn)
        r5_cmpc = np.maximum(dists[:, -1], 1e-3)
        df_cat["log_rho5"] = np.log10((k_nn - 1) / ((4.0 / 3.0) * np.pi * r5_cmpc**3))

        # Relative clustercentric distance r / r200 (convert dpos from cMpc to proper kpc)
        gpos_cmpc = np.mod(
            df_cat[["GroupCentreOfPotential_x", "GroupCentreOfPotential_y", "GroupCentreOfPotential_z"]].to_numpy(dtype=np.float64),
            EAGLE_BOX_CMPC,
        )
        dpos = pos_cmpc - gpos_cmpc
        dpos -= EAGLE_BOX_CMPC * np.round(dpos / EAGLE_BOX_CMPC)
        d_proper_kpc = np.linalg.norm(dpos, axis=1) * 1000.0 / (1.0 + z_obs)
        r200_kpc = np.maximum(df_cat["Group_R_Crit200"].to_numpy(dtype=np.float64), 1e-3)
        is_central = (df_cat["SubGroupNumber"].to_numpy(dtype=np.int64) == 0).astype(int)
        df_cat["is_central"] = is_central
        df_cat["r_over_r200"] = np.where(is_central == 1, 0.0, np.clip(d_proper_kpc / r200_kpc, 0.0, 5.0))

        # Avoid duplicate lineages across snapshots via TopLeafID
        df_cat = df_cat[~df_cat["TopLeafID"].isin(seen_topleafs)].copy()

        # Stratified sample across stellar mass
        df_cat["log_mstar"] = np.log10(df_cat["MassType_Star"].to_numpy(dtype=np.float64))
        df_cat = df_cat.sort_values("log_mstar").reset_index(drop=True)
        if len(df_cat) > TARGET_PER_SNAP:
            # Stratified across 12 mass quantiles
            bins = np.array_split(np.arange(len(df_cat)), 12)
            per_bin = TARGET_PER_SNAP // 12
            pick = []
            for b in bins:
                take = min(len(b), per_bin)
                pick.extend(rng.choice(b, size=take, replace=False).tolist())
            pick = np.sort(np.array(pick))
            df_sel = df_cat.iloc[pick].reset_index(drop=True)
        else:
            df_sel = df_cat

        seen_topleafs.update(df_sel["TopLeafID"].astype(int).tolist())
        for _, row in df_sel.iterrows():
            mstar_v = float(row["MassType_Star"])
            mgas_v = max(float(row["MassType_Gas"]), 0.0)
            sfr_v = max(float(row["StarFormationRate"]), 0.0)
            m200_v = max(float(row["Group_M_Crit200"]), 1e8)
            selected_rows.append(
                {
                    "sim": "EAGLE (RefL0100N1504)",
                    "snap": int(snap),
                    "z_obs": float(z_obs),
                    "age_obs_gyr": float(age_obs),
                    "GalaxyID": int(row["GalaxyID"]),
                    "LastProgID": int(row["LastProgID"]),
                    "TopLeafID": int(row["TopLeafID"]),
                    "subfind_id": int(row["GalaxyID"]),
                    "is_central": int(row["is_central"]),
                    "log_mstar": float(np.log10(mstar_v)),
                    "log_ssfr": float(np.log10(np.clip(sfr_v / mstar_v, 1e-13, 1e-7))),
                    "f_gas": float(mgas_v / max(mgas_v + mstar_v, 1.0)),
                    "log_zstar": float(np.log10(max(float(row["Stars_Metallicity"]) / Z_SOLAR, 10**-2.5))),
                    "log_re_kpc": float(np.log10(max(float(row["HalfMassRad_Star"]), 0.05))),
                    "log_m200": float(np.log10(m200_v)),
                    "r_over_r200": float(row["r_over_r200"]),
                    "log_rho5": float(row["log_rho5"]),
                    "color_ug": float(row["u_nodust"] - row["g_nodust"]) if pd.notna(row["u_nodust"]) else np.nan,
                    "color_gr": float(row["g_nodust"] - row["r_nodust"]) if pd.notna(row["g_nodust"]) else np.nan,
                    "color_ri": float(row["r_nodust"] - row["i_nodust"]) if pd.notna(row["r_nodust"]) else np.nan,
                }
            )

    print(f"\nTotal EAGLE galaxies selected: {len(selected_rows):,}", flush=True)

    # SQLite cache for parsed trees
    cache_db = DERIVED_DIR / "eagle_crossval_cache.sqlite"
    with sqlite3.connect(cache_db) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS eagle_trees (galaxy_id INTEGER PRIMARY KEY, status TEXT, payload_json TEXT)"
        )
        conn.commit()
        cached = {int(g) for (g,) in conn.execute("SELECT galaxy_id FROM eagle_trees").fetchall()}

    todo = [r for r in selected_rows if r["GalaxyID"] not in cached]
    print(f"Cached: {len(selected_rows) - len(todo)}, To fetch: {len(todo)}", flush=True)

    # Batch-fetch progenitor trees in chunks of 20 galaxies using GalaxyID BETWEEN clauses
    BATCH_SIZE = 20
    batches = [todo[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    tl = threading.local()
    lock = threading.Lock()

    def _get_sess() -> requests.Session:
        s = getattr(tl, "s", None)
        if s is None:
            s = requests.Session()
            s.auth = (user, pw)
            tl.s = s
        return s

    def _fetch_batch(batch_rows: list[dict]) -> list[tuple[int, str, str | None]]:
        s = _get_sess()
        clauses = " OR ".join(
            f"(GalaxyID BETWEEN {r['GalaxyID']} AND {r['LastProgID']})" for r in batch_rows
        )
        sql = f"""
        SELECT GalaxyID, DescendantID, TopLeafID, SnapNum,
               MassType_Star, MassType_Gas, StarFormationRate, Stars_Metallicity
        FROM RefL0100N1504_SubHalo
        WHERE ({clauses}) AND MassType_Star >= 1e7
        """
        df_nodes = run_sql_csv(s, url, sql, timeout=240)
        out: list[tuple[int, str, str | None]] = []
        for r in batch_rows:
            g0, g1 = r["GalaxyID"], r["LastProgID"]
            if df_nodes.empty:
                out.append((g0, "empty", None))
                continue
            sub = df_nodes[(df_nodes["GalaxyID"] >= g0) & (df_nodes["GalaxyID"] <= g1)]
            parsed = extract_eagle_tree(r, sub, snap_age)
            if parsed is None:
                out.append((g0, "short_mpb", None))
            else:
                out.append((g0, "ok", json.dumps(parsed)))
        return out

    if batches:
        done_gals = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_fetch_batch, b) for b in batches]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                with lock, sqlite3.connect(cache_db) as conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO eagle_trees (galaxy_id, status, payload_json) VALUES (?, ?, ?)",
                        res,
                    )
                    conn.commit()
                done_gals += len(res)
                if done_gals % 100 == 0 or done_gals == len(todo):
                    print(f"  EAGLE trees fetched: {done_gals}/{len(todo)}", flush=True)

    # Assemble final parquet + npz
    with sqlite3.connect(cache_db) as conn:
        rows = conn.execute("SELECT galaxy_id, status, payload_json FROM eagle_trees").fetchall()
    parsed_map = {int(g): json.loads(p) for g, st, p in rows if st == "ok" and p}

    meta_rows = []
    vm_l, mpb_l, nm_l, lmu_l, fg_l, fgp_l = [], [], [], [], [], []
    for r in selected_rows:
        gid = r["GalaxyID"]
        if gid not in parsed_map:
            continue
        d = parsed_map[gid]
        row_out = {k: v for k, v in r.items() if k not in ("GalaxyID", "LastProgID", "TopLeafID")}
        row_out["t50_gyr"] = d["t50_gyr"]
        row_out["main_leaf_id"] = r["TopLeafID"]
        meta_rows.append(row_out)
        vm_l.append(d["valid_mask"])
        mpb_l.append(d["mpb_features"])
        nm_l.append(d["n_mergers"])
        lmu_l.append(d["merger_log_mu"])
        fg_l.append(d["merger_fgas"])
        fgp_l.append(d["merger_fgas_pair"])

    meta_df = pd.DataFrame(meta_rows)
    trees = {
        "t_grid": T_GRID,
        "valid_mask": np.array(vm_l, dtype=bool),
        "mpb_features": np.array(mpb_l, dtype=np.float32),
        "n_mergers": np.array(nm_l, dtype=np.int32),
        "merger_log_mu": np.array(lmu_l, dtype=np.float32),
        "merger_fgas": np.array(fg_l, dtype=np.float32),
        "merger_fgas_pair": np.array(fgp_l, dtype=np.float32),
    }

    meta_df.to_parquet(DERIVED_DIR / "cross_eagle_metadata.parquet", index=False)
    np.savez_compressed(DERIVED_DIR / "cross_eagle_trees.npz", **trees)
    print(f"\nSaved EAGLE (RefL0100N1504): {len(meta_df):,} galaxies", flush=True)
    print(meta_df.groupby("snap")["z_obs"].agg(["count", "mean"]).to_string(), flush=True)
    # Quick sanity check on merger counts and f_gas_pair
    has_m = (trees["n_mergers"] > 0).any(axis=1)
    fgp_valid = trees["merger_fgas_pair"][trees["n_mergers"][:, :, None] > np.arange(MAX_MERGERS_PER_STEP)]
    print(
        f"Galaxies with >=1 merger (mu>=0.05): {has_m.sum()}/{len(meta_df)} ({100*has_m.mean():.1f}%), "
        f"total merger branches: {len(fgp_valid)}, median f_gas_pair: {np.median(fgp_valid):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
