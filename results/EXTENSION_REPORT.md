# MergerTreeInfoLimit v2 — 4拡張 実装・実験レポート

更新日: 2026-12-29  
対象プロジェクト: `MergerTreeInfoLimit`（拡張スイート v2）  
新規コード: `src/tree_gnn_v2.py`, `scripts/22_fetch_multiz_tng100.py`, `scripts/23_fetch_cross_sim_datasets.py`, `scripts/24_train_v2_suite.py`, `scripts/25_evaluate_extensions.py`, `scripts/26_make_extension_figures.py`

---

## 1. 拡張①：観測赤方偏移の連続条件付け（$0 \le z_{\mathrm{obs}} \le 3$）と未学習赤方偏移較正

- **データ拡張**: TNG100-1 の学習・評価範囲を $z_{\mathrm{obs}} \in \{0.000, 0.503, 0.997, 2.002, 3.008\}$（snap 99, 67, 50, 33, 25）へ拡張し、さらに**学習に一切使用しない未学習赤方偏移 3 時代**（$z=0.197$ [SDSS/DESI 帯]、$z=1.496$ [Cosmic Noon / JWST 帯]、$z=2.444$ [JWST 高赤方偏移帯]）を追加取得。空間 $3\times 3\times 3$ ブロック・FoF・スナップショット間系譜（`MainLeafProgenitorID` 重複 388 件を除外）の 3 重リーク防止を施した **11,659 銀河**（Train 7,582 / Val 2,017 / Test 1,650 / Unseen-$z$ 410）を構築。
- **モデル拡張（`ConditionalTreeGNNv2`）**: $z_{\mathrm{obs}}$ を連続量として 8 次元の滑らかなフーリエ・宇宙年齢埋め込み $\phi(z_{\mathrm{obs}}, t_{\mathrm{age}})$ に変換し、各自己回帰ステップで宇宙年齢比 $t_{\mathrm{lb}} / t_{\mathrm{age}}(z_{\mathrm{obs}})$ を注入するとともに、$t_{\mathrm{age}}(z_{\mathrm{obs}}) - t_{\mathrm{lb}} < 0.5\,\text{Gyr}$ の非物理領域を自動マスクして観測時点より過去（$z > z_{\mathrm{obs}}$）のみを生成。
- **主な結果（`L2_PopStruct`、`results/v2/ext1_multiz_calibration.csv`）**:

| Snap | $z_{\mathrm{obs}}$ | 区分 | $N$ | $\Delta\log M_*$ 80% cov | $f_{\mathrm{gas}}$ 80% cov | 1 Gyr CRPS Skill | $t_{50}$ CRPS [Gyr] | $t_{50}$ 80% cov | Major AUROC (0–1.5 Gyr) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 99 | 0.000 | Seen (test) | 475 | 87.4% | 78.5% | 0.250 | 0.443 | 86.1% | 0.715 |
| **84** | **0.197** | **Unseen (SDSS/DESI)** | **146** | **88.3%** | **79.0%** | **0.349** | **0.401** | **87.7%** | — |
| 67 | 0.503 | Seen (test) | 461 | 80.7% | 80.1% | 0.444 | 0.450 | 76.1% | 0.766 |
| 50 | 0.997 | Seen (test) | 491 | 81.6% | 82.2% | 0.520 | 0.245 | 78.6% | 0.746 |
| **40** | **1.496** | **Unseen (Cosmic Noon)** | **150** | **80.7%** | **82.9%** | **0.560** | **0.114** | **82.0%** | **0.696** |
| 33 | 2.002 | Seen (test) | 136 | 78.1% | 81.5% | 0.418 | 0.075 | 78.7% | 0.683 |
| **29** | **2.444** | **Unseen (JWST)** | **114** | **70.6%** | **77.6%** | **0.378** | **0.059** | **67.5%** | **0.646** |
| 25 | 3.008 | Seen (test) | 87 | 74.3% | 82.8% | 0.271 | 0.050 | 67.8% | 0.604 |

→ 未学習赤方偏移（$z=0.20, 1.50, 2.44$）でも学習済み赤方偏移の補間曲線上に滑らかに乗り、特に $z=1.50$ では 80% 信用区間カバレッジ 80.7–82.9%・1 Gyr CRPS Skill `0.560` と極めて良好に較正。

---

## 2. 拡張②：両銀河ガス分率による Wet / Dry 合体事後確率と SFR・金属量・色の制約力

- **定義**: 各ノードに恒星質量・ガス質量・SFR を保持し、合体直前の**両銀河の合算ガス分率** $f_{\mathrm{gas,pair}} = (M_{\mathrm{gas,pri}} + M_{\mathrm{gas,sec}}) / (M_{\mathrm{gas,pri}} + M_{\mathrm{gas,sec}} + M_{\star,\mathrm{pri}} + M_{\star,\mathrm{sec}})$ を予測対象とした（TNG100-1 の総束縛ガス分率分布に基づき $f_{\mathrm{gas,pair}} \ge 0.90$ [$M_{\mathrm{gas}}/M_\star \ge 9$] を gas-rich/wet、$< 0.90$ を gas-depleted/dry と定義；TNG100-1 で 78% / 22%）。
- **観測量制約ラダー（0–3 Gyr 窓、$\mu \ge 0.10$、`results/v2/ext2_wet_dry_constraints.csv`）**:

| 観測量レベル | Wet/Dry AUROC | Brier Skill | ECE | $\Delta H_{\text{wet\|merger}}$ [bits] |
| :--- | :---: | :---: | :---: | :---: |
| `L0_Prior` ($z_{\mathrm{obs}}$) | 0.701 | 0.000 | 0.057 | 0.017 |
| `L0_MstarOnly` ($+M_*$) | 0.836 | 0.255 | 0.054 | 0.163 |
| **`L1_Basic` ($+\mathrm{SFR}$)** | **0.849** | **0.293** | **0.045** | **0.182** |
| **`L1_plus_Z` ($+Z_*$)** | **0.854** | 0.292 | 0.054 | 0.148 |
| **`L1_plus_Color` ($+\text{Color}$)** | 0.846 | 0.287 | 0.047 | **0.196** |
| `L1_plus_Re` ($+R_e$) | 0.848 | 0.284 | **0.035** | 0.178 |
| `L1_plus_fgas` ($+f_{\mathrm{gas}}$) | 0.858 | 0.319 | 0.043 | 0.221 |
| `L2_PopStruct` (全星種族・構造) | 0.855 | 0.312 | 0.065 | **0.242** |
| `L3_Env` ($+\text{環境}$) | **0.862** | **0.320** | 0.052 | 0.225 |

→ $M_*$ 単体から **SFR を加えることで Brier Skill が `+0.038`（0.255 → 0.293）・ECE が `0.045` へ改善**し、さらに **$Z_*$ で AUROC `0.854`**、**色でエントロピー減少量 `0.196 bits`**、**$f_{\mathrm{gas}}$・全星種族＋環境で AUROC `0.862`・$\Delta H = 0.242$ bits** まで wet/dry 縮退が解ける。

---

## 3. 拡張③：観測量の情報限界と個別観測量（$+Z_*, +R_e, +\mathrm{Env}, +\mathrm{Color}$）のエントロピー減少量マップ

- 同一 $z_{\mathrm{obs}}$ の事前確率（`L0_Prior`）と比較し、ルックバック時間（0–7 Gyr、1 Gyr 刻み）× 恒星質量比（Minor `0.05–0.10` / Intermediate `0.10–0.25` / Major `>=0.25`）× 枝種別（All / Wet / Dry）で平均エントロピー減少量 $\Delta H = H(p_{\mathrm{prior}}) - \mathbb{E}[H(p_{\mathrm{post}})]$ と情報地平線 $t_{\mathrm{info}}$（$\Delta H / H_{\mathrm{prior}} \ge 5\%$）を地図化（`fig_ext3_entropy_reduction_map.pdf`）。
- **主知見**:
  - **基本観測量 `L1_Basic` ($z_{\mathrm{obs}}, M_*, \mathrm{SFR}$)**: Major 合体（$\mu \ge 0.25$）では 0–4 Gyr で $\Delta H / H_{\mathrm{prior}} = 7.7\text{–}13.3\%$（AUROC 0.863）・情報地平線 $t_{\mathrm{info}} = 6.0\,\text{Gyr}$ に達するが、**Minor（0.05–0.10）および Intermediate（0.10–0.25）では全時代で $< 5\%$（0.3–4.7%）に留まり事前分布へ縮退**する。
  - **個別観測量（$+Z_*$, $+R_e$, $+\mathrm{Env}$）の特異的貢献**:
    - **`+Z_*`（金属量）** と **`+Env`（環境密度）** は **Minor 合体（$0.05 \le \mu < 0.10$）の全時代（0–7 Gyr）で `+12〜+26 millibits` の顕著なエントロピー減少**をもたらし、基本観測量では完全に縮退していた小質量合体枝の情報を引き出す。
    - **`+R_e`（有効半径）** は直近 0–1 Gyr の Minor 合体で `+22 millibits` の強い制約を与える。
    - 全星種族・構造を統合した **`L2_PopStruct`** では Minor・Interm・Major すべてで 5–14% のエントロピー減少を達成し、Major の情報地平線を **7.0 Gyr** まで拡張する。

---

## 4. 拡張④：異なるシミュレーションでのゼロショット検証（Cross-Simulation Validation）

TNG100-1 で学習した `L2_Phys` モデルを**再学習せずゼロショット**で 5 つの独立シミュレーションへ適用（`results/v2/ext4_cross_sim_merger_time.csv`, `ext4_cross_sim_wet_dry.csv`、`scripts/28_fetch_eagle_crosssim.py`）：
- **EAGLE (`RefL0100N1504`)**（$N=1,198$；100 cMpc ボックス、ANARCHY SPH + 熱的確率的 AGN フィードバック + **独立の `D-Trees` 合体ツリー**）
- **CAMELS-SIMBA**（$N=5,116$ 構築 / 1,200 評価；Gizmo MFM + SIMBA AGN ジェットフィードバック）
- **CAMELS-Astrid**（$N=419$；MP-Gadget SPH + Astrid BH/フィードバック）
- **Illustris-1**（$N=480$；旧 Illustris ラジオモード泡フィードバック・色付き）
- **TNG300-1**（$N=480$；8 倍粗解像度・大質量領域）

| シミュレーション | 合体時刻 80% cov (All / Major) | 合体時刻バイアス [Gyr] (All / Major) | 合体時刻 MAE [Gyr] | 実測 Wet 率 | 予測 Wet 率 | Wet/Dry ECE | Wet/Dry AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TNG100-1 (In-Domain)** | 87.5% / 88.8% | `-0.025` / `+0.227` | 1.12 | 54.5% | 51.2% | 0.033 | 0.878 |
| **TNG300-1 (8×粗解像度)** | 84.4% / 82.5% | `-0.080` / `-0.156` | 1.14 | 46.4% | 33.3% | 0.134 | 0.828 |
| **EAGLE (`RefL0100N1504`)** | **85.9% / 92.9%** | **`-0.247`** / **`+0.150`** | 1.01 | **69.6%** | **71.8%** | **0.026** | **0.822** |
| **CAMELS-SIMBA** | **91.8% / 93.3%** | `-0.312` / `+0.513` | **0.99** | **79.7%** | **81.6%** | 0.045 | 0.726 |
| **Illustris-1** | 76.4% / 85.0% | **`-0.707`** / `-0.238` | 1.19 | 36.2% | 27.4% | 0.116 | 0.823 |
| **CAMELS-Astrid** | 78.8% / 84.3% | **`-1.376`** / `-0.893` | 1.84 | 97.1% | 83.6% | 0.135 | **0.889** |

- **物理モデル依存性の明確な分離**:
  1. **合体時刻の較正とバイアス**: 全 5 シミュレーションで 80% 信用区間カバレッジは **76–93%** と頑健に保たれる一方（EAGLE では All `85.9%`・Major `92.9%`・Major MAE `0.89 Gyr`）、中央値推定バイアスはサブグリッド物理の違いを鋭敏に反映する（TNG300-1: `-0.08 Gyr`、EAGLE: `-0.25 Gyr`、SIMBA: `-0.31 Gyr`、Illustris-1: `-0.71 Gyr`、Astrid: `-1.38 Gyr`；いずれも高赤方偏移 $z \ge 1.5$ ほどバイアスが縮小）。
  2. **Wet / Dry 確率の較正**: **EAGLE (`RefL0100N1504`)** に対しては SPH 流体解法かつ別系統の `D-Trees` マージャーツリーであるにもかかわらず、TNG 学習モデルが **実測 69.6% vs 予測 71.8%（バイアス `+0.021`, ECE `0.026` — 全 6 系統中最小, AUROC `0.822`）** と驚異的なゼロショット較正を示し、**CAMELS-SIMBA** でも **実測 79.7% vs 予測 81.6%（ECE `0.045`）** を達成。一方、**Astrid** ではハローガス保持率の高さ（実測 97.1% vs 予測 83.6%, バイアス `-0.135`）、**Illustris-1** では AGN 泡による CGM ガス枯渇（実測 36.2% vs 予測 27.4%, バイアス `-0.087`）という、各シミュレーション固有のガスフィードバック物理の差異が較正シフトとして定量化された。

---

## 5. 観測誤差伝播（SDSS/DESI・JWST）と実観測銀河（SDSS DR10 / MaNGA 1,500 天体）への適用

- **スクリプト**: `scripts/27_survey_noise_and_real_sdss.py`
- **観測誤差伝播（`results/v2/ext5_noise_propagation_summary.csv`）**:
  - 誤差を無視した Naive 入力では 80% 信用区間カバレッジが **69.4%（SDSS/DESI）・60.3%（JWST）** へ低下するが、**モンテカルロ誤差伝播（16 ドロー × 4 ツリー）により 80.8%（SDSS/DESI）・81.0%（JWST）へ完全回復**（$t_{50}$ カバレッジも 78.7% / 77.7% へ回復）。Major 合体 AUROC（0–2 Gyr）は SDSS/DESI で `0.807`、JWST で `0.776` を維持。
- **実銀河適用（SDSS DR10 405 天体 ＋ SDSS-IV MaNGA 1,095 天体 = 1,500 天体、`results/v2/ext5_real_sdss_manga_summary.csv`）**:
  - **Quiescent ($N=377$)**: 推定形成時間 $t_{50} = 6.97\,\text{Gyr}$（IQR `0.49 Gyr`）、$P(\text{wet}\mid\text{merger}) = 0.164$
  - **Green Valley ($N=770$)**: $t_{50} = 6.59\,\text{Gyr}$（IQR `1.30 Gyr`）、$P(\text{wet}\mid\text{merger}) = 0.223$
  - **Star-Forming ($N=353$)**: $t_{50} = 5.66\,\text{Gyr}$（IQR `1.88 Gyr`）、$P(\text{wet}\mid\text{merger}) = 0.359$
  - 実観測の $M_*$–$\mathrm{sSFR}$ 平面上で、ダウンサイジングおよび星形成銀河のガス豊富合体 vs 静穏銀河のドライ合体系列を明瞭に復元。

---

## 6. 新規生成図一覧
- `figures/fig_ext1_multiz_calibration.pdf` / `.png`
- `figures/fig_ext2_wet_dry_constraints.pdf` / `.png`
- `figures/fig_ext3_entropy_reduction_map.pdf` / `.png`
- `figures/fig_ext4_cross_sim_validation.pdf` / `.png`
- `figures/fig_ext5_real_survey_application.pdf` / `.png`
