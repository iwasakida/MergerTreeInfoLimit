# Conditional Tree-GNN による銀河合体史生成と観測量の情報限界 — 最終実験レポート（L0〜L4 全5階層 ＋ TNG300-1 クロス検証）

更新日: 2026-12-26  
対象プロジェクト: `MergerTreeInfoLimit`  
データソース: IllustrisTNG **TNG100-1**（9,858 銀河；Group Catalog + `SubLink_gal` + `stellar_circs`）＋ **TNG300-1**（480 銀河；ゼロショット・クロス検証）

---

## 1. 実験構成
- **TNG100-1 学習・評価標本**: $z_{\text{obs}} \in \{0.000, 0.503, 0.997\}$（snap 99, 67, 50）から層化抽出した 10,002 銀河より、空間 $3\times 3\times 3$ ブロック（FoF 独立）分割かつスナップショット間系譜重複 144 件を除外した **9,858 銀河**（Train 6,607 / Val 1,813 / Test 1,438）。`stellar_circs.hdf5`（円軌道率 $f_{\text{disk}}$, バルジ比, 比角運動量 $j_*$, 3D扁平率 $c/a$）は **9,858/9,858（100.0%）** 一致結合。
- **TNG300-1 ゼロショット検証標本**: 体積約 20 倍・質量分解能 8 倍粗の TNG300-1 から 3 時代×4 質量帯（$\log M_* \in [9.5, 12.5]$）で抽出した **480 銀河**。再学習なしで TNG100-1 学習済みモデルへ入力し、解像度・大質量領域へのドメインシフト耐性を検証。

---

## 2. L0〜L4 全5階層の事後較正とツリー統計再現性（TNG100-1 独立テスト 1,438 銀河 × $S=64$ 本 = 460,160 生成ツリー）

| 階層 | 条件次元 | Val Loss | $\Delta\log M_*$ 80% cov | $f_{\text{gas}}$ 80% cov | $t_{50}$ CRPS [Gyr] | Major 比率 (真値 37.5%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_Prior` | 1 | -3.687 | 81.0% | 82.3% | 0.589 | 31.5% |
| `L1_Basic` | 3 | -3.861 | 82.4% | 80.9% | 0.488 | 38.0% |
| `L2_PopStruct` | 9 | -4.157 | 82.8% | 79.1% | **0.342 (-42%)** | 33.4% |
| `L3_Env` | 13 | -4.071 | 82.8% | 82.6% | 0.355 (-40%) | 38.2% |
| `L4_Kinematics` | 18 | -4.124 | **81.0%** | **80.5%** | 0.367 (-38%) | **37.9%** |

---

## 3. 主結果：どの観測量が「どの過去・どの物理」の縮退を解くか

各観測量階層は、合体史の **互いに異なる側面・時間スケール** の縮退を明確に解消することが確認された：

1. **L1 → L2（星種族・構造・色・ガス比）**:
   - 恒星質量成長史 $\Delta\log M_*(t_{\text{lb}})$ の CRPS Skill を **0.213 → 0.489（2.3倍）** へ引き上げ、形成時間 $t_{50}$ の誤差を Prior 比 **-42%** 削減（中央値は真値 `3.534 Gyr` を有効数字4桁で一致再現）。
2. **L2 → L3（周辺環境：中心/衛星・$M_{200}$・$R/R_{200}$・$\rho_5$）**:
   - ガス比 $f_{\text{gas}}(t_{\text{lb}})$ の **長期領域（$t_{\text{lb}} \ge 4.0\,\text{Gyr}$）** で `L2` を統計的に有意に上回り続ける（5.5 Gyr: `0.458` vs `0.415`, 7.0 Gyr: `0.377` vs `0.326`）。銀河内部量だけでは縮退する「数 Gyr 前のガス剥離・保持史」を環境が制約することを実証。
3. **L3 → L4（恒星運動学・3D形状：$f_{\text{disk}}, f_{\text{bulge}}, j_*, c/a$）— 最大の新知見**:
   - **Major merger（$\mu \ge 0.25$）の識別性能を全累積窓（0–1 Gyr 〜 0–7 Gyr）で単独トップへ押し上げる**（Fig. 2a）：
     - **0–1 Gyr**: `L0 0.608` → `L1 0.727` → `L2 0.817` → `L3 0.834` → **`L4 0.883`（L3 比 +0.049、Prior 比 +0.275）**
     - **0–2 Gyr**: `L3 0.828` → **`L4 0.862`** / **0–3 Gyr**: `L3 0.814` → **`L4 0.845`** / **0–6 Gyr**: `L3 0.789` → **`L4 0.835`**
   - スライディング 1 Gyr 窓でも `L4` は全時代で `L3` を上回る（0–1 Gyr: `0.883`, 1–2 Gyr: `0.804`, 2–3 Gyr: `0.776`, 5–6 Gyr: `0.737`）。
   - 恒星質量成長史 $\Delta\log M_*$ でも $t_{\text{lb}} = 0.5\text{–}3.5\,\text{Gyr}$ の全点で全階層トップとなり、**CRPS Skill 0.50 の壁を突破（1.5 Gyr で 0.518）**。
4. **赤方偏移別の情報地平線（Fig. 3a）**:
   - $z_{\text{obs}}=1.0$（1 Gyr で 0.55 → 5 Gyr で 0.09）、$z_{\text{obs}}=0.5$（1.5 Gyr で 0.49 → 7 Gyr で 0.11）、$z_{\text{obs}}=0.0$（3–7 Gyr で 0.35–0.37 維持）と、宇宙論的時間スケールに応じた情報地平線の伸縮が鮮明に分離。

---

## 4. TNG300-1 ゼロショット・クロス検証（解像度 8 倍粗・大質量領域への外挿、Fig. 5）

| 指標（`L2_PopStruct`） | TNG100-1（In-Domain） | TNG300-1（Zero-Shot） | 解釈 |
| :--- | :---: | :---: | :--- |
| $\Delta\log M_*$ 80% カバレッジ | 82.8% | **80.4%** | **解像度に対して極めて頑健** |
| $\log Z_*$ 80% カバレッジ | 83.7% | **78.1%** | 良好に転移 |
| 形成時間 $t_{50}$ CRPS [Gyr] | 0.342 | **0.324** (Prior 比 -59%) | 大質量帯を含め高精度に転移 |
| Major merger AUROC（0–2 Gyr） | 0.825 | **0.909** (0–4 Gyr: **0.872**) | 極めて高く転移 |
| $f_{\text{gas}}$ 80% カバレッジ | 79.1% | **64.8%** | **解像度依存のドメインシフトを検出** |
| $\log\text{sSFR}$ 80% カバレッジ | 79.5% | **65.1%** | **解像度依存のドメインシフトを検出** |

---

## 5. 全成果物（論文品質の図 5 枚＋全集計表）
- [fig1_info_limit_curves.pdf](file:///Users/daiki/Desktop/研究/MergerTreeInfoLimit/figures/fig1_info_limit_curves.pdf) — L0〜L4 の 4 物理量情報限界曲線（CRPS Skill + 95% CI）
- [fig2_merger_degeneracy_map.pdf](file:///Users/daiki/Desktop/研究/MergerTreeInfoLimit/figures/fig2_merger_degeneracy_map.pdf) — L1〜L4 の合体検出 AUROC と種別×時間マップ
- [fig3_redshift_and_calibration.pdf](file:///Users/daiki/Desktop/研究/MergerTreeInfoLimit/figures/fig3_redshift_and_calibration.pdf) — 赤方偏移別の情報地平線と PIT 事後較正
- [fig4_posterior_tree_examples.pdf](file:///Users/daiki/Desktop/研究/MergerTreeInfoLimit/figures/fig4_posterior_tree_examples.pdf) — 個別テスト銀河の生成事後ファン vs 真の合体史
- [fig5_tng300_cross_validation.pdf](file:///Users/daiki/Desktop/研究/MergerTreeInfoLimit/figures/fig5_tng300_cross_validation.pdf) — TNG100-1 vs TNG300-1 ゼロショット・クロス検証
