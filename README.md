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

## Extended Analysis (v2): Multi-$z$ ($0 \le z \le 3$), Wet/Dry Constraints, Entropy Maps & Cross-Simulation Validation

![Information limit and single-observable entropy reduction map](figures/fig_ext3_entropy_reduction_map.png)

- **Continuous Multi-Redshift Conditioning ($0 \le z_{\mathrm{obs}} \le 3$)**: Expanded TNG100-1 to **11,659** leak-free galaxies across 5 training epochs ($z \in \{0.0, 0.5, 1.0, 2.0, 3.0\}$) plus **3 strictly unseen redshifts** ($z = 0.20$ SDSS/DESI, $z = 1.50$ Cosmic Noon, $z = 2.44$ JWST). Achieves smooth zero-shot interpolation with **71–88%** 80% CI coverage on unseen epochs (e.g., $z = 1.50$: 80.7–82.9% coverage, 1 Gyr CRPS Skill `0.560`; [`fig_ext1_multiz_calibration.pdf`](figures/fig_ext1_multiz_calibration.pdf)).
- **Both-Galaxies Wet / Dry Merger Posteriors**: Predicts pre-merger pair gas fraction $f_{\mathrm{gas,pair}}$ jointly with $\log_{10}\mu$. Adding SFR (`L1_Basic`), $Z_\star$, optical colors, $f_{\mathrm{gas}}$, and environment progressively lifts 0–3 Gyr wet/dry AUROC from `0.701` (prior) and `0.836` ($M_\star$ only) to **`0.862`** ($\Delta H = 0.225\text{–}0.242$ bits, ECE `0.035–0.052`; [`fig_ext2_wet_dry_constraints.pdf`](figures/fig_ext2_wet_dry_constraints.pdf)).
- **Single-Observable Entropy Reduction Maps**: While basic observables $(z, M_\star, \mathrm{SFR})$ constrain Major mergers ($\mu \ge 0.25$) out to $t_{\mathrm{info}} = 6.0\,$Gyr, Minor mergers ($0.05 \le \mu < 0.10$) remain degenerate ($<5\%$ entropy reduction). Adding **`+Env` (`+21.3 mbits`)**, **`+Z_*` (`+19.1 mbits`)**, or **`+R_e` (`+22 mbits` at 0–1 Gyr)** individually breaks minor-merger degeneracy ([`fig_ext3_entropy_reduction_map.pdf`](figures/fig_ext3_entropy_reduction_map.pdf)).
- **Zero-Shot Cross-Simulation Validation (EAGLE, SIMBA, Astrid, Illustris-1, TNG300-1)**: Evaluating TNG100-1-trained `L2_Phys` zero-shot across five independent simulations maintains **76–93%** merger-time 80% CI coverage while cleanly separating feedback-driven merger-time biases (TNG300 `-0.08`, EAGLE `-0.25`, SIMBA `-0.31`, Illustris-1 `-0.71`, Astrid `-1.38 Gyr`) and wet/dry reliability (**EAGLE `RefL0100N1504` ECE `0.026`**, empirical 69.6% vs. predicted 71.8%, AUROC `0.822`; **CAMELS-SIMBA ECE `0.045`**, empirical 79.7% vs. predicted 81.6%; [`fig_ext4_cross_sim_validation.pdf`](figures/fig_ext4_cross_sim_validation.pdf), [`results/EXTENSION_REPORT.md`](results/EXTENSION_REPORT.md)).
- **Observational Error Propagation & Real Survey Application (SDSS DR10 / MaNGA 1,500 Galaxies)**: Monte Carlo error propagation restores nominal 80% coverage from `69.4%` (SDSS/DESI) and `60.3%` (JWST) back to **`80.8%`** and **`81.0%`** while keeping 0–2 Gyr major-merger AUROC at `0.807` / `0.776`. Direct application to **1,500 real galaxies** (SDSS DR10 + SDSS-IV MaNGA) recovers older $t_{50}$ (`6.97 Gyr`) and drier mergers (`P(wet|merger) = 0.164`) in quiescent systems vs. younger $t_{50}$ (`5.66 Gyr`) and wetter mergers (`0.359`) on the star-forming main sequence ([`fig_ext5_real_survey_application.pdf`](figures/fig_ext5_real_survey_application.pdf)).

## Repository Structure & Reproduction

| Path | Contents |
| --- | --- |
| [`paper/`](paper/) | Manuscript PDF (`manuscript.pdf`), LaTeX source (`manuscript.tex`), `references.bib`, and `OUTLINE_JA.md` |
| [`src/tree_gnn.py`](src/tree_gnn.py), [`src/tree_gnn_v2.py`](src/tree_gnn_v2.py) | Conditional Autoregressive Tree-GNN (v1 L0–L4 & v2 continuous-$z$ + pair wet/dry) |
| [`scripts/`](scripts/) | End-to-end TNG100-1/300-1 (`01_`–`08_`) & v2 multi-$z$ / EAGLE / SIMBA / Astrid / Illustris-1 / SDSS-MaNGA suite (`22_`–`28_`) |
| [`figures/`](figures/) & [`results/`](results/) | Publication PDF/PNG figures (`fig1`–`fig5`, `fig_ext1`–`fig_ext4`), summary CSVs, `SUMMARY_REPORT.md`, `EXTENSION_REPORT.md` |
| [**GalaxyFlow256**](https://github.com/iwasakida/GalaxyFlow256) | Standalone repository for 256×256 galaxy image preprocessing & Conditional Latent Flow Matching |

```sh
uv sync --python 3.12
# Requires TNG_API_KEY from https://www.tng-project.org/
# Core v1 (L0-L4 + TNG300-1)
uv run python scripts/01_fetch_tng_catalogs.py --target-per-snap 3334
uv run python scripts/02_fetch_sublink_trees.py --max-per-snap 3334 --workers 24
uv run python scripts/06_fetch_kinematics.py
uv run python scripts/03_train_tree_gnn.py
uv run python scripts/04_evaluate_info_limits.py
uv run python scripts/05_make_figures.py
uv run python scripts/07_fetch_tng300_crossval.py
uv run python scripts/08_eval_tng300_crossval.py

# Extended v2 (0<=z<=3, wet/dry, entropy maps, EAGLE/SIMBA/Astrid/Illustris-1 cross-sim)
uv run python scripts/22_fetch_multiz_tng100.py --workers 24
uv run python scripts/23_fetch_cross_sim_datasets.py
uv run python scripts/28_fetch_eagle_crosssim.py  # Requires EAGLE_USER / EAGLE_PASS
uv run python scripts/24_train_v2_suite.py --epochs 45 --skip-existing
uv run python scripts/25_evaluate_extensions.py
uv run python scripts/26_make_extension_figures.py
uv run python scripts/27_survey_noise_and_real_sdss.py
```
