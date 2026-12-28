# MergerTreeInfoLimit

**Mapping the Information Limits of Galaxy Observables in Reconstructing Baryonic Merger Trees with Conditional Tree-GNNs**

**English** | [日本語 (Japanese)](README.ja.md)

> **Paper (Quick Access):** [**Open Manuscript PDF (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX Source (`paper/manuscript.tex`)](paper/manuscript.tex) · [Japanese Outline (`paper/OUTLINE_JA.md`)](paper/OUTLINE_JA.md) · [Detailed Report (`results/SUMMARY_REPORT.md`)](results/SUMMARY_REPORT.md)

## Conditional Merger-Tree Visualization (Tree-GNN + 256×256 Latent Flow Matching)

Each merger-tree node's physical properties $(M_\star, \mathrm{SFR})$ sampled by our Conditional Tree-GNN are rendered into realistic 256×256 nearby galaxy images using our companion model [**GalaxyFlow256**](https://github.com/iwasakida/GalaxyFlow256):

![Cosmic Merger Tree visualized with Conditional Tree-GNN and 256x256 Latent Flow Matching](figures/fig_gnn_diffusion_merger_tree_clean.png)

<details>
<summary><b>View Annotated Version (Lookback Time, log M*, log SFR)</b></summary>

![Annotated GNN Merger Tree with 256x256 Latent Flow Matching galaxies](figures/fig_gnn_diffusion_merger_tree_annotated.png)

</details>

---

## Information Limits of Galaxy Observables (L0–L4)

![Information limit curves L0 through L4 showing CRPS skill gain over lookback time](figures/fig1_info_limit_curves.png)

---

## Data Used

- **IllustrisTNG TNG100-1 baryonic merger trees**: **9,858** galaxies across three observation epochs $z_{\mathrm{obs}} \in \{0.0, 0.5, 1.0\}$, paired with **7 Gyr pruned `SubLink_gal` baryonic merger trees** (Rodriguez-Gomez+2015 pruning; main progenitor trajectories of $\Delta\log_{10} M_\star$, $f_{\mathrm{gas}}$, $\log_{10}\mathrm{sSFR}$, $\log_{10} Z_\star$ plus discrete wet/dry merger branches with mass ratio $\mu \ge 0.05$) and stellar kinematics/3D shape from `stellar_circs.hdf5`.
- **Triple leak-free split**: Strictly disjoint by 3D spatial block, FoF host group, and cross-redshift progenitor/descendant lineage, yielding **1,438** independent held-out test galaxies.
- **Zero-shot cross-simulation validation**: **480** galaxies from the $8\times$ coarser-resolution **TNG300-1** volume, evaluated strictly zero-shot without retraining.

## Methodology

- **Autoregressive Conditional Tree-GNN**: Generates calibrated posterior ensembles ($S=64$ sampled trees per galaxy) of $p(T \mid x_{\mathrm{obs}})$ using 4 typed tree edges, Feature-wise Linear Modulation (FiLM) conditioning on single-epoch observables, and Mixture Density Network (MDN) heads for continuous progenitor trajectories and discrete merger branch events.
- **Five nested observational tiers (L0–L4)**: Systematically isolates information gain as observables are added:
  - **L0 (Prior)**: $z_{\mathrm{obs}}$ only
  - **L1 (Basic)**: L0 $+ \log M_\star, \log\mathrm{sSFR}$
  - **L2 (+Pop/Struct)**: L1 $+ \log Z_\star, \log R_e$, colors, $f_{\mathrm{gas}}$
  - **L3 (+Env)**: L2 $+$ central/satellite flag, $M_{200c}, R/R_{200c}, \rho_5$
  - **L4 (+Kinematics)**: L3 $+$ stellar circularities, specific angular momentum $j_\star$, 3D $c/a$
- **Probabilistic evaluation**: Quantifies continuous trajectory skill via CRPS Skill Score vs. L0 prior, posterior calibration via 80% credible-interval coverage, formation time ($t_{50}$) CRPS, and merger-history detectability via AUROC across cumulative lookback windows.

## Key Findings

![Merger degeneracy map showing AUROC by merger type and lookback window](figures/fig2_merger_degeneracy_map.png)

| Tier | Conditioning Observables | Key Finding |
| :--- | :--- | :--- |
| **L0: Prior** | $z_{\mathrm{obs}}$ | Epoch baseline prior ($t_{50}$ CRPS `0.589 Gyr`) |
| **L1: Basic** | L0 $+ \log M_\star, \log\mathrm{sSFR}$ | Peak $\Delta\log M_\star$ CRPS Skill `0.213` |
| **L2: +Pop/Struct** | L1 $+ \log Z_\star, \log R_e$, colors, $f_{\mathrm{gas}}$ | **2.3× mass-assembly skill** (`0.489`), $t_{50}$ CRPS `-42%` (`0.342 Gyr`) |
| **L3: +Env** | L2 $+$ central/sat, $M_{200c}, R/R_{200c}, \rho_5$ | Breaks **long-timescale ($t_{\mathrm{lb}} \ge 4\,$Gyr) gas-stripping degeneracy** (`+0.04–0.05` skill) |
| **L4: +Kinematics** | L3 $+$ stellar circularities, $j_\star$, 3D $c/a$ | **Top Major-merger AUROC across all windows** (`0.883` at 0–1 Gyr) & `>0.50` mass skill (`0.518`) |

- **Well-calibrated posteriors**: Achieves **79–84%** empirical coverage for nominal 80% credible intervals across all five tiers while reproducing merger rates, major/wet fractions, and $t_{50}$ distributions.
- **TNG300-1 zero-shot transfer & resolution boundary**: Across the $8\times$ coarser TNG300-1 volume, $\Delta\log M_\star$ (80% coverage **80.4%**), $t_{50}$ (CRPS **0.324 Gyr**), and Major-merger detection (0–2 Gyr AUROC **0.909**) transfer robustly, while $f_{\mathrm{gas}}$ and $\log\mathrm{sSFR}$ drop to $\sim 65\%$ coverage—pinpointing the resolution domain-shift boundary.

## Repository Structure & Reproduction

| Path | Contents |
| --- | --- |
| [`paper/`](paper/) | Manuscript PDF (`manuscript.pdf`), LaTeX source (`manuscript.tex`), `references.bib`, and `OUTLINE_JA.md` |
| [`src/tree_gnn.py`](src/tree_gnn.py) | Conditional Autoregressive Tree-GNN (4 edge types + FiLM + MDN) |
| [`scripts/`](scripts/) | End-to-end TNG100-1 & TNG300-1 data fetch, L0–L4 training, evaluation, and figure generation (`01_`–`08_`) |
| [`figures/`](figures/) & [`results/`](results/) | Publication PDF/PNG figures (Figs. 1–5 + cosmic merger tree visualizations), summary CSVs, and `SUMMARY_REPORT.md` |
| [**GalaxyFlow256**](https://github.com/iwasakida/GalaxyFlow256) | Standalone repository for 256×256 galaxy image preprocessing & Conditional Latent Flow Matching |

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
