# MergerTreeInfoLimit

**Mapping the Information Limits of Galaxy Observables in Reconstructing Baryonic Merger Trees with Conditional Tree-GNNs**

**[Open Manuscript PDF](paper/manuscript.pdf)** · [LaTeX Source](paper/manuscript.tex) · [日本語 README](README.ja.md) · [Japanese Outline & Abstract](paper/OUTLINE_JA.md) · [Detailed Report](results/SUMMARY_REPORT.md)

---

## Overview

Observations capture each galaxy at only a single snapshot in cosmic time, making the reconstruction of its merger history a fundamentally one-to-many inverse problem. This repository implements an **Autoregressive Conditional Tree Graph Neural Network (Conditional Tree-GNN)** that generates calibrated posterior ensembles of **7 Gyr pruned baryonic merger trees** (main progenitor branch trajectories of $\Delta\log_{10} M_*$, $f_{\mathrm{gas}}$, $\log_{10}\mathrm{sSFR}$, $\log_{10} Z_*$ plus discrete wet/dry merger branches with $\mu \ge 0.05$) conditioned on single-epoch galaxy observables across $z_{\mathrm{obs}} \in \{0.0, 0.5, 1.0\}$.

Using **9,858 IllustrisTNG TNG100-1 galaxies** (strictly leak-free spatial-block, FoF-group, and cross-redshift lineage-disjoint split; 1,438 test galaxies) and **480 TNG300-1 galaxies** for zero-shot cross-validation, we map how five nested observational tiers break degeneracy across lookback time:

| Tier | Conditioning Observables | Key Finding |
| :--- | :--- | :--- |
| **L0: Prior** | $z_{\mathrm{obs}}$ | Epoch baseline prior ($t_{50}$ CRPS `0.589 Gyr`) |
| **L1: Basic** | L0 $+ \log M_*, \log\mathrm{sSFR}$ | Peak $\Delta\log M_*$ CRPS Skill `0.213` |
| **L2: +Pop/Struct** | L1 $+ \log Z_*, \log R_e$, colors, $f_{\mathrm{gas}}$ | **2.3× mass-assembly skill** (`0.489`), $t_{50}$ CRPS `-42%` (`0.342 Gyr`) |
| **L3: +Env** | L2 $+$ central/sat, $M_{200c}, R/R_{200c}, \rho_5$ | Breaks **long-timescale ($t_{\mathrm{lb}} \ge 4$ Gyr) gas-stripping degeneracy** (`+0.04–0.05` skill) |
| **L4: +Kinematics** | L3 $+$ stellar circularities, $j_*$, 3D $c/a$ | **Top Major-merger AUROC across all windows** (`0.883` at 0–1 Gyr) & `>0.50` mass skill (`0.518`) |

## Key Figures

![Information Limit Curves L0-L4](figures/fig1_info_limit_curves.png)
![Merger Degeneracy Map](figures/fig2_merger_degeneracy_map.png)
![TNG300-1 Zero-Shot Cross-Validation](figures/fig5_tng300_cross_validation.png)

## Repository Structure

```text
MergerTreeInfoLimit/
├── src/tree_gnn.py                  # Conditional Autoregressive Tree-GNN (4 edge types + FiLM + MDN)
├── scripts/
│   ├── 01_fetch_tng_catalogs.py     # TNG100-1 Group Catalog fetch & spatial/FoF split
│   ├── 02_fetch_sublink_trees.py    # SubLink_gal tree fetch & Rodriguez-Gomez+2015 pruning
│   ├── 03_train_tree_gnn.py         # Train L0–L4 models
│   ├── 04_evaluate_info_limits.py   # Posterior sampling (S=64), calibration, CRPS skill, AUROC
│   ├── 05_make_figures.py           # Publication figures (Figs. 1–4)
│   ├── 06_fetch_kinematics.py       # TNG100-1 stellar_circs.hdf5 kinematics & 3D shape merge
│   ├── 07_fetch_tng300_crossval.py  # TNG300-1 480-galaxy cross-validation set
│   └── 08_eval_tng300_crossval.py   # Zero-shot TNG300-1 evaluation & Fig. 5
├── paper/
│   ├── manuscript.tex               # Complete English LaTeX draft
│   ├── references.bib               # BibTeX references
│   └── OUTLINE_JA.md                # Japanese abstract & section outline
├── figures/                         # Publication PDF + PNG figures (Figs. 1–5)
└── results/                         # Summary CSV tables and SUMMARY_REPORT.md
```

## Reproduction

```sh
uv sync --python 3.12
# Requires TNG_API_KEY from https://www.tng-project.org/
uv run python scripts/01_fetch_tng_catalogs.py --target-per-snap 3334
uv run python scripts/02_fetch_sublink_trees.py --max-per-snap 3334 --workers 24
uv run python scripts/06_fetch_kinematics.py
uv run python scripts/03_train_tree_gnn.py
uv run python scripts/04_evaluate_info_limits.py
uv run python scripts/05_make_figures.py
uv run python scripts/07_fetch_tng300_crossval.py
uv run python scripts/08_eval_tng300_crossval.py
```
