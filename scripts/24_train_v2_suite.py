#!/usr/bin/env python3
"""Train ConditionalTreeGNNv2 across all multi-redshift & single-observable ablation levels."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tree_gnn_v2 import ConditionalTreeGNNv2, OBS_LEVELS_V2

DERIVED_DIR = ROOT / "data" / "derived"
RESULTS_DIR = ROOT / "results" / "v2"
MODELS_DIR = RESULTS_DIR / "models"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_v2_data():
    meta = pd.read_parquet(DERIVED_DIR / "v2_multiz_metadata.parquet")
    npz = np.load(DERIVED_DIR / "v2_multiz_trees.npz")
    return meta, {k: npz[k] for k in npz.files}


def train_level_v2(
    level_name: str,
    obs_cols: list[str],
    meta: pd.DataFrame,
    trees: dict[str, np.ndarray],
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 512,
    lr: float = 2.4e-3,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    train_idx = np.where(meta["split"].to_numpy() == "train")[0]
    val_idx = np.where(meta["split"].to_numpy() == "val")[0]

    obs_raw = meta[obs_cols].to_numpy(dtype=np.float32)
    obs_mean = obs_raw[train_idx].mean(axis=0)
    obs_std = np.maximum(obs_raw[train_idx].std(axis=0), 1e-4)
    obs_norm = (obs_raw - obs_mean) / obs_std

    z_obs_all = meta["z_obs"].to_numpy(dtype=np.float32)
    age_obs_all = meta["age_obs_gyr"].to_numpy(dtype=np.float32)

    mpb_raw = trees["mpb_features"].astype(np.float32)
    vm = trees["valid_mask"]
    tr_vm = vm[train_idx, 1:]
    tr_mpb = mpb_raw[train_idx, 1:, :][tr_vm]
    mpb_mean = tr_mpb.mean(axis=0).astype(np.float32)
    mpb_std = np.maximum(tr_mpb.std(axis=0), 1e-3).astype(np.float32)
    mpb_norm = (mpb_raw - mpb_mean.reshape(1, 1, -1)) / mpb_std.reshape(1, 1, -1)

    t_grid = torch.tensor(trees["t_grid"], dtype=torch.float32, device=device)

    def make_loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.tensor(obs_norm[indices], dtype=torch.float32),
            torch.tensor(z_obs_all[indices], dtype=torch.float32),
            torch.tensor(age_obs_all[indices], dtype=torch.float32),
            torch.tensor(mpb_norm[indices], dtype=torch.float32),
            torch.tensor(trees["n_mergers"][indices], dtype=torch.long),
            torch.tensor(trees["merger_log_mu"][indices], dtype=torch.float32),
            torch.tensor(trees["merger_fgas_pair"][indices], dtype=torch.float32),
            torch.tensor(vm[indices], dtype=torch.bool),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)

    model = ConditionalTreeGNNv2(
        obs_dim=len(obs_cols),
        hidden_dim=160,
        n_gnn_layers=3,
        dropout=0.10,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    patience = 14
    no_improve = 0
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for ox, zo, ao, mpb, nm, lmu, fgp, vmask in train_loader:
            ox, zo, ao, mpb, nm, lmu, fgp, vmask = (
                ox.to(device), zo.to(device), ao.to(device), mpb.to(device),
                nm.to(device), lmu.to(device), fgp.to(device), vmask.to(device),
            )
            optimizer.zero_grad()
            out = model.compute_loss(ox, zo, ao, mpb, nm, lmu, fgp, vmask, t_grid)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(out["loss"].item()))
        scheduler.step()

        model.eval()
        val_totals, val_mpbs, val_mcs, val_mfs = [], [], [], []
        with torch.no_grad():
            for ox, zo, ao, mpb, nm, lmu, fgp, vmask in val_loader:
                ox, zo, ao, mpb, nm, lmu, fgp, vmask = (
                    ox.to(device), zo.to(device), ao.to(device), mpb.to(device),
                    nm.to(device), lmu.to(device), fgp.to(device), vmask.to(device),
                )
                out = model.compute_loss(ox, zo, ao, mpb, nm, lmu, fgp, vmask, t_grid)
                val_totals.append(float(out["loss"].item()))
                val_mpbs.append(float(out["loss_mpb"].item()))
                val_mcs.append(float(out["loss_mcount"].item()))
                val_mfs.append(float(out["loss_mfeat"].item()))

        tr_mean = float(np.mean(tr_losses))
        va_mean = float(np.mean(val_totals))
        history.append(
            {
                "epoch": ep,
                "train_loss": tr_mean,
                "val_loss": va_mean,
                "val_mpb": float(np.mean(val_mpbs)),
                "val_mcount": float(np.mean(val_mcs)),
                "val_mfeat": float(np.mean(val_mfs)),
            }
        )

        if va_mean < best_val - 1e-4:
            best_val = va_mean
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

        if ep % 10 == 0 or ep == 1:
            print(
                f"  [{level_name}] ep {ep:02d} | train={tr_mean:.4f} | val={va_mean:.4f} "
                f"(mpb={history[-1]['val_mpb']:.3f}, mc={history[-1]['val_mcount']:.3f}, mf={history[-1]['val_mfeat']:.3f})",
                flush=True,
            )

    elapsed = time.time() - t0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / f"{level_name}.pt"
    torch.save(
        {
            "level_name": level_name,
            "obs_cols": obs_cols,
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "mpb_mean": mpb_mean,
            "mpb_std": mpb_std,
            "model_state": best_state,
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "hidden_dim": 160,
            "n_gnn_layers": 3,
        },
        ckpt_path,
    )
    pd.DataFrame(history).to_csv(RESULTS_DIR / f"history_{level_name}.csv", index=False)
    print(f"  -> Saved {ckpt_path.name} (best_val={best_val:.4f} at ep {best_epoch}, {elapsed:.1f}s)\n", flush=True)
    return {
        "level": level_name,
        "n_obs_features": len(obs_cols),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_seconds": round(elapsed, 1),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", nargs="*", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--epochs", type=int, default=65)
    args = parser.parse_args()

    meta, trees = load_v2_data()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training ConditionalTreeGNNv2 on device: {device}")
    print(
        f"Dataset: total={len(meta)}, train={(meta['split']=='train').sum()}, "
        f"val={(meta['split']=='val').sum()}, test={(meta['split']=='test').sum()}, "
        f"unseen_z={(meta['split']=='unseen_z').sum()}\n",
        flush=True,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target_levels = args.levels if args.levels else list(OBS_LEVELS_V2.keys())
    summary_path = RESULTS_DIR / "training_summary_v2.csv"
    existing_rows: dict[str, dict] = {}
    if summary_path.exists():
        for r in pd.read_csv(summary_path).to_dict(orient="records"):
            existing_rows[r["level"]] = r

    for level_name in target_levels:
        ckpt = MODELS_DIR / f"{level_name}.pt"
        if args.skip_existing and ckpt.exists():
            print(f"=== Skipping {level_name} (checkpoint exists) ===", flush=True)
            continue
        obs_cols = OBS_LEVELS_V2[level_name]
        print(f"=== Training {level_name} ({len(obs_cols)} features: {obs_cols}) ===", flush=True)
        s = train_level_v2(level_name, obs_cols, meta, trees, device=device, epochs=args.epochs)
        existing_rows[level_name] = s
        ordered = [existing_rows[lv] for lv in OBS_LEVELS_V2 if lv in existing_rows]
        pd.DataFrame(ordered).to_csv(summary_path, index=False)

    ordered = [existing_rows[lv] for lv in OBS_LEVELS_V2 if lv in existing_rows]
    summary_df = pd.DataFrame(ordered)
    summary_df.to_csv(summary_path, index=False)
    print("Training summary v2:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
