#!/usr/bin/env python3
"""Fetch TNG100-1 stellar_circs.hdf5 and merge kinematic observables into tree_metadata.parquet."""

from __future__ import annotations

import csv
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DERIVED_DIR = ROOT / "data" / "derived"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"

URL = "https://www.tng-project.org/api/TNG100-1/files/stellar_circs.hdf5"
DEST = RAW_DIR / "stellar_circs.hdf5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_manifest(source_url: str, rel_path: str, path: Path) -> None:
    existing = set()
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", newline="") as f:
            existing = {row["filename"] for row in csv.DictReader(f)}
    if rel_path in existing:
        return
    with MANIFEST_PATH.open("a", newline="") as f:
        writer = csv.writer(f)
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


def download_stellar_circs() -> None:
    if DEST.exists() and DEST.stat().st_size > 0:
        print(f"[cached] {DEST}")
        append_manifest(URL, str(DEST.relative_to(ROOT / "data")), DEST)
        return
    api_key = os.environ.get("TNG_API_KEY")
    if not api_key:
        raise RuntimeError("TNG_API_KEY is not set.")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".hdf5.part")
    print(f"[fetch] {URL} -> {DEST}")
    with requests.get(URL, headers={"api-key": api_key}, stream=True, timeout=180) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(DEST)
    append_manifest(URL, str(DEST.relative_to(ROOT / "data")), DEST)
    print(f"Downloaded {DEST.stat().st_size / 1e6:.1f} MB")


def merge_kinematics() -> None:
    meta = pd.read_parquet(DERIVED_DIR / "tree_metadata.parquet")
    with h5py.File(DEST, "r") as f:
        print("Top-level groups sample:", list(f.keys())[:10])
        # Inspect Snapshot_99 keys
        s99 = f["Snapshot_99"]
        print("Snapshot_99 fields:", list(s99.keys()))

        # Map each snapshot's SubfindID -> kinematic & 3D shape features
        kin_cols = {
            "circ_above07": np.full(len(meta), np.nan, dtype=np.float32),
            "circ_twice_below0": np.full(len(meta), np.nan, dtype=np.float32),
            "circ_above07_minus_below": np.full(len(meta), np.nan, dtype=np.float32),
            "log_spec_ang_mom": np.full(len(meta), np.nan, dtype=np.float32),
            "shape_c_over_a": np.full(len(meta), np.nan, dtype=np.float32),
            "kin_valid": np.zeros(len(meta), dtype=np.int8),
        }

        for snap in sorted(meta["snap"].unique()):
            grp_name = f"Snapshot_{int(snap)}"
            if grp_name not in f:
                print(f"Warning: {grp_name} not in stellar_circs.hdf5")
                continue
            g = f[grp_name]
            sub_ids = g["SubfindID"][:]
            c07 = g["CircAbove07Frac"][:].astype(np.float32)
            c0_2 = g["CircTwiceBelow0Frac"][:].astype(np.float32)
            c07_m = g["CircAbove07MinusBelowNeg07Frac"][:].astype(np.float32)
            # SpecificAngMom: shape (N,) or (N, 3)
            j_raw = g["SpecificAngMom"][:].astype(np.float64)
            if j_raw.ndim == 2:
                j_mag = np.linalg.norm(j_raw, axis=1)
            else:
                j_mag = np.abs(j_raw)
            log_j = np.log10(np.maximum(j_mag, 1.0)).astype(np.float32)
            # 3D flattening c/a from sorted ReducedMassTensorEigenVals
            eig = np.sort(np.maximum(g["ReducedMassTensorEigenVals"][:].astype(np.float64), 1e-12), axis=1)
            c_over_a = np.clip(eig[:, 0] / eig[:, 2], 0.05, 1.0).astype(np.float32)

            id_to_pos = {int(sid): idx for idx, sid in enumerate(sub_ids)}
            rows_idx = np.where(meta["snap"].to_numpy() == snap)[0]
            matched = 0
            for r_i in rows_idx:
                sid = int(meta.at[r_i, "subfind_id"])
                pos = id_to_pos.get(sid)
                if pos is not None and np.isfinite(c07[pos]) and np.isfinite(c0_2[pos]):
                    kin_cols["circ_above07"][r_i] = c07[pos]
                    kin_cols["circ_twice_below0"][r_i] = c0_2[pos]
                    kin_cols["circ_above07_minus_below"][r_i] = c07_m[pos]
                    kin_cols["log_spec_ang_mom"][r_i] = log_j[pos]
                    kin_cols["shape_c_over_a"][r_i] = c_over_a[pos]
                    kin_cols["kin_valid"][r_i] = 1
                    matched += 1
            print(f"  snap {snap}: matched {matched}/{len(rows_idx)} galaxies ({100*matched/len(rows_idx):.1f}%)")

    # Impute any rare unmatched entries using train-set median
    train_mask = meta["split"].to_numpy() == "train"
    for col in [
        "circ_above07",
        "circ_twice_below0",
        "circ_above07_minus_below",
        "log_spec_ang_mom",
        "shape_c_over_a",
    ]:
        vals = kin_cols[col]
        med = float(np.nanmedian(vals[train_mask]))
        vals = np.where(np.isfinite(vals), vals, med).astype(np.float32)
        meta[col] = vals
    meta["kin_valid"] = kin_cols["kin_valid"]

    meta.to_parquet(DERIVED_DIR / "tree_metadata.parquet", index=False)
    print(f"Updated {DERIVED_DIR / 'tree_metadata.parquet'} with kinematics (valid: {meta['kin_valid'].sum()}/{len(meta)})")


def main() -> None:
    download_stellar_circs()
    merge_kinematics()


if __name__ == "__main__":
    main()
