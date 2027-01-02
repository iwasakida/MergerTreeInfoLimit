# MergerTreeInfoLimit

**条件付き Tree-GNN によるバリオン付き銀河合体ツリーの生成と「観測量の情報限界（縮退）」の可視化**

[English](README.md) | **日本語 (Japanese)**

> **論文へのクイックアクセス:** [**論文 PDF を開く (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX 原稿 (`paper/manuscript.tex`)](paper/manuscript.tex) · [日本語要旨・章立て (`paper/OUTLINE_JA.md`)](paper/OUTLINE_JA.md) · [詳細レポート (`results/SUMMARY_REPORT.md`)](results/SUMMARY_REPORT.md)

## 条件付きマージャーツリーの銀河画像可視化（Tree-GNN × 256×256 Latent Flow Matching）

Conditional Tree-GNN が生成した合体ツリーの各ノード物理量 $(M_\star, \mathrm{SFR})$ を、別リポジトリとして整理した 256×256 近傍銀河生成モデル [**GalaxyFlow256**](https://github.com/iwasakida/GalaxyFlow256) に通して可視化した合体ツリーです。

![Conditional Tree-GNN と 256x256 Latent Flow Matching によるコズミック・マージャーツリー可視化](figures/fig_gnn_diffusion_merger_tree_clean.png)

<details>
<summary><b>注釈付きバージョンを見る（Lookback Time・log M*・log SFR 付き）</b></summary>

![注釈付き GNN マージャーツリー可視化](figures/fig_gnn_diffusion_merger_tree_annotated.png)

</details>

---

## 観測量の情報限界（L0〜L4 階層比較）

![観測量5階層 L0-L4 による過去7 Gyr の物理履歴復元スキル（情報限界曲線）](figures/fig1_info_limit_curves.png)

---

## 使用データ

- **IllustrisTNG TNG100-1 バリオン付き合体ツリー**：観測赤方偏移 $z_{\mathrm{obs}} \in \{0.0, 0.5, 1.0\}$ の **9,858 銀河**に対し、過去 **7 Gyr の剪定済み `SubLink_gal` バリオン合体ツリー**（主系列の $\Delta\log_{10} M_\star$, $f_{\mathrm{gas}}$, $\log_{10}\mathrm{sSFR}$, $\log_{10} Z_\star$ 軌道＋質量比 $\mu \ge 0.05$ の Wet/Dry 合体枝）と `stellar_circs.hdf5` 由来の恒星運動学・3D 形状を統合。
- **3 重リーク防止分割**：3D 空間ブロック・FoF 群・スナップショット間系譜（祖先/子孫）のすべてを分離した厳格な分割（独立テスト **1,438 銀河**）。
- **ゼロショット・クロスシミュレーション検証**：解像度が 8 倍粗い別ボックス **TNG300-1 の 480 銀河**を再学習なしで評価。

## 手法

- **自己回帰型 Conditional Tree-GNN**：4 種類のツリーエッジ・観測量による FiLM 条件付け・混合密度ネットワーク（MDN）出力ヘッドにより、単一エポック観測量 $x_{\mathrm{obs}}$ から合体ツリーの事後分布 $p(T \mid x_{\mathrm{obs}})$ を直接サンプリング（1 銀河あたり $S=64$ 本の事後アンサンブル生成）。
- **観測量 5 階層（L0〜L4）の入れ子比較**：観測量を追加した際の情報獲得と縮退解消を定量化：
  - **L0（Prior）**：$z_{\mathrm{obs}}$ のみ
  - **L1（基本量）**：L0 $+ \log M_\star, \log\mathrm{sSFR}$
  - **L2（+星種族・構造）**：L1 $+ \log Z_\star, \log R_e$、色、$f_{\mathrm{gas}}$
  - **L3（+環境）**：L2 $+$ 中心/衛星区分、$M_{200c}, R/R_{200c}, \rho_5$
  - **L4（+運動学・3D形状）**：L3 $+$ 恒星円軌道比、比角運動量 $j_\star$、3D 軸比 $c/a$
- **確率的評価**：L0 基準に対する CRPS Skill Score、80% 信用区間カバレッジによる事後較正、形成時間 $t_{50}$ の CRPS、累積ルックバック時間窓ごとの合体検出 AUROC を計測。

## 主な成果

![合体タイプ別・ルックバック時間窓別の合体検出 AUROC（縮退マップ）](figures/fig2_merger_degeneracy_map.png)

| 階層 | 条件付け観測量 | 主な知見 |
| :--- | :--- | :--- |
| **L0: Prior** | $z_{\mathrm{obs}}$ | 赤方偏移ベースの事前分布（$t_{50}$ CRPS `0.589 Gyr`） |
| **L1: Basic** | L0 $+ \log M_\star, \log\mathrm{sSFR}$ | $\Delta\log M_\star$ の最大 CRPS Skill `0.213` |
| **L2: +Pop/Struct** | L1 $+ \log Z_\star, \log R_e$, 色, $f_{\mathrm{gas}}$ | **質量成長史スキル 2.3 倍**（`0.489`）、$t_{50}$ CRPS `-42%`（`0.342 Gyr`） |
| **L3: +Env** | L2 $+$ 中心/衛星, $M_{200c}, R/R_{200c}, \rho_5$ | **長期（$t_{\mathrm{lb}} \ge 4\,$Gyr）ガス剥離史の縮退を特異的に解消**（`+0.04–0.05` skill） |
| **L4: +Kinematics** | L3 $+$ 恒星円軌道比, $j_\star$, 3D $c/a$ | **全時間窓で Major 合体 AUROC 単独トップ**（0–1 Gyr で `0.883`）＆質量スキル `>0.50`（`0.518`） |

- **高精度な事後較正**：全 5 階層で 80% 信用区間カバレッジ **79–84%** を達成し、合体率・Major/Wet 比率・$t_{50}$ 分布を高精度に再現。
- **TNG300-1 ゼロショット転移と解像度境界**：8 倍粗い別シミュレーションでも $\Delta\log M_\star$（80% カバレッジ **80.4%**）・$t_{50}$（CRPS **0.324 Gyr**）・Major 合体検出（0–2 Gyr AUROC **0.909**）は極めて頑健に転移する一方、$f_{\mathrm{gas}}$・$\log\mathrm{sSFR}$ は約 65% へ低下する解像度ドメインシフト境界を特定。

## 拡張解析（v2）：連続赤方偏移（$0 \le z \le 3$）・Wet/Dry・エントロピー減少量マップ・クロスシミュレーション検証

![基本観測量と個別観測量追加によるエントロピー減少量マップ](figures/fig_ext3_entropy_reduction_map.png)

- **連続赤方偏移条件付け（$0 \le z_{\mathrm{obs}} \le 3$）と未学習 $z$ 較正**：TNG100-1 を **11,659 銀河**（学習 5 時代＋未学習 3 時代 [$z=0.20, 1.50, 2.44$]）へ拡張。未学習赤方偏移でも 80% 信用区間カバレッジ **71–88%**（特に $z=1.50$ で 80.7–82.9%、1 Gyr CRPS Skill `0.560`）と滑らかに較正（[`fig_ext1_multiz_calibration.pdf`](figures/fig_ext1_multiz_calibration.pdf)）。
- **両銀河ガス分率による Wet / Dry 合体制約**：合体直前の両銀河合算ガス分率 $f_{\mathrm{gas,pair}}$ を予測し、SFR・$Z_\star$・色・$f_{\mathrm{gas}}$・環境の追加で 0–3 Gyr Wet/Dry AUROC が `0.701`（Prior）→ `0.836`（$M_\star$ のみ）→ `0.849`（+SFR）→ **`0.862`**（`L3_Env`, $\Delta H = 0.225\text{–}0.242$ bits）へ向上（[`fig_ext2_wet_dry_constraints.pdf`](figures/fig_ext2_wet_dry_constraints.pdf)）。
- **個別観測量エントロピー減少量マップ**：基本量 $(z, M_\star, \mathrm{SFR})$ は Major 合体（$\mu \ge 0.25$）を 6.0 Gyr 前まで制約するが Minor（$0.05\text{–}0.10$）は全時代 $<5\%$ で縮退。**`+Env`（`+21.3 mbits`）・`+Z_*`（`+19.1 mbits`）・`+R_e`（直近 0–1 Gyr `+22 mbits`）** の個別追加が Minor 合体の縮退を特異的に解消（[`fig_ext3_entropy_reduction_map.pdf`](figures/fig_ext3_entropy_reduction_map.pdf)）。
- **ゼロショット・クロスシミュレーション検証（EAGLE / SIMBA / Astrid / Illustris-1 / TNG300-1）**：TNG100-1 学習済み `L2_Phys` を再学習なしで 5 系統へ適用し、全系統で合体時刻 80% カバレッジ **76–93%** を維持しつつ物理モデル差によるバイアス（EAGLE `-0.25`, SIMBA `-0.31`, Illustris-1 `-0.71`, Astrid `-1.38 Gyr`）と Wet/Dry 較正（**EAGLE `RefL0100N1504` ECE `0.026`・AUROC `0.822`**, **SIMBA ECE `0.045`**）を分離（[`fig_ext4_cross_sim_validation.pdf`](figures/fig_ext4_cross_sim_validation.pdf)、[`results/EXTENSION_REPORT.md`](results/EXTENSION_REPORT.md)）。
- **観測誤差伝播と実観測銀河（SDSS DR10＋MaNGA 1,500 天体）への適用**：モンテカルロ誤差伝播により SDSS/DESI・JWST 誤差下の 80% カバレッジを `69.4%` / `60.3%` から **`80.8%` / `81.0%`** へ回復（Major AUROC `0.807` / `0.776`）。実観測 1,500 天体への直接適用でも、静穏銀河（$t_{50}=6.97\,$Gyr, $P(\text{wet}\mid\text{merger})=0.164$）対 星形成銀河（$t_{50}=5.66\,$Gyr, $0.359$）の進化系列を明瞭に復元（[`fig_ext5_real_survey_application.pdf`](figures/fig_ext5_real_survey_application.pdf)）。

## リポジトリ構成と再現手順

| パス | 内容 |
| --- | --- |
| [`paper/`](paper/) | 論文 PDF（`manuscript.pdf`）、LaTeX 原稿（`manuscript.tex`）、`references.bib`、`OUTLINE_JA.md` |
| [`src/tree_gnn.py`](src/tree_gnn.py), [`src/tree_gnn_v2.py`](src/tree_gnn_v2.py) | Conditional Autoregressive Tree-GNN 実装（v1 L0–L4 & v2 連続 $z$・両銀河 wet/dry） |
| [`scripts/`](scripts/) | TNG100-1・TNG300-1（`01_`〜`08_`）および v2 マルチ $z$・EAGLE/SIMBA/Astrid/Illustris-1・SDSS/MaNGA スイート（`22_`〜`28_`） |
| [`figures/`](figures/)・[`results/`](results/) | 論文図（`fig1`–`fig5`, `fig_ext1`–`fig_ext4`）、集計 CSV、`SUMMARY_REPORT.md`、`EXTENSION_REPORT.md` |
| [**GalaxyFlow256**](https://github.com/iwasakida/GalaxyFlow256) | 256×256 銀河画像の前処理・Latent Flow Matching モデル本体（別リポジトリ） |

```sh
uv sync --python 3.12
# https://www.tng-project.org/ から取得した TNG_API_KEY が必要
# コア v1（L0〜L4 ＋ TNG300-1）
uv run python scripts/01_fetch_tng_catalogs.py --target-per-snap 3334
uv run python scripts/02_fetch_sublink_trees.py --max-per-snap 3334 --workers 24
uv run python scripts/06_fetch_kinematics.py
uv run python scripts/03_train_tree_gnn.py
uv run python scripts/04_evaluate_info_limits.py
uv run python scripts/05_make_figures.py
uv run python scripts/07_fetch_tng300_crossval.py
uv run python scripts/08_eval_tng300_crossval.py

# 拡張 v2（0<=z<=3、wet/dry、エントロピーマップ、EAGLE/SIMBA/Astrid/Illustris-1 クロス検証）
uv run python scripts/22_fetch_multiz_tng100.py --workers 24
uv run python scripts/23_fetch_cross_sim_datasets.py
uv run python scripts/28_fetch_eagle_crosssim.py  # EAGLE_USER / EAGLE_PASS が必要
uv run python scripts/24_train_v2_suite.py --epochs 45 --skip-existing
uv run python scripts/25_evaluate_extensions.py
uv run python scripts/26_make_extension_figures.py
uv run python scripts/27_survey_noise_and_real_sdss.py
```
