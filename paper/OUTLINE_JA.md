# 論文ドラフト構成・日本語要旨（OUTLINE_JA）

**仮題**:  
**Mapping the Information Limits of Galaxy Observables in Reconstructing Baryonic Merger Trees with Conditional Tree-GNNs**  
（条件付き Tree-GNN によるバリオン付き銀河合体ツリーの生成と観測量の情報限界の可視化）

**著者**: Daiki Iwasaki

---

## 日本語要旨（Abstract）
個々の銀河を観測できるのは宇宙史の単一スナップショットに限られるため、現在の観測量から過去の合体史を復元する問題は本質的に「1対多（縮退）」の逆問題である。従来の機械学習研究は、ダークマターハローの順問題合体ツリー生成（FLORAH-Tree 等）か、銀河観測量からスカラー要約量（ex-situ 率など）を推定する枠組み（ERGO-ML 等）に分断されていた。本研究では、任意の観測赤方偏移 $z_{\text{obs}} \in \{0.0, 0.5, 1.0\}$ の銀河観測量から、過去 7 Gyr のバリオン付き剪定合体ツリー（主系列の $\Delta\log M_*, f_{\text{gas}}, \log\text{sSFR}, \log Z_*$ 軌道＋質量比 $\mu \ge 0.05$ の合体枝と Wet/Dry 区分）の事後分布 $p(T \mid x_{\text{obs}})$ を直接生成する自己回帰型 **Conditional Tree-GNN** を構築した。IllustrisTNG TNG100-1 の 9,858 銀河（空間ブロック・FoF 群・スナップショット間系譜の3重リーク防止分割、独立テスト 1,438 銀河）に対し、観測量を5段階（L0: $z_{\text{obs}}$ のみ → L1: $+M_*, \text{sSFR}$ → L2: $+Z_*, R_e$, 色, $f_{\text{gas}}$ → L3: $+$環境 → L4: $+$恒星運動学・3D形状）に増やして生成アンサンブル（計 460,160 ツリー）を評価した結果、全階層で 80% 信用区間カバレッジ 79–84% の良好な事後較正を達成しつつ、各観測量が異なる物理・時間スケールの縮退を解くことを実証した。すなわち、(1) 星種族・構造（L2）は $\Delta\log M_*$ の CRPS Skill を 0.213→0.489（2.3倍）へ向上させ形成時間 $t_{50}$ の CRPS を Prior 比 -42% 削減し、(2) 環境（L3）は $t_{\text{lb}} \ge 4\,\text{Gyr}$ の長期ガス剥離史の縮退を特異的に解消し、(3) 運動学・3D形状（L4）は Major merger（$\mu \ge 0.25$）の識別 AUROC を全時間窓で単独トップへ押し上げる（直近 0–1 Gyr で 0.834→0.883、Prior 比 +0.275）。さらに、解像度が 8 倍粗い TNG300-1 の 480 銀河へのゼロショット・クロス検証により、$\Delta\log M_*$（80% カバレッジ 80.4%）と Major merger（0–2 Gyr AUROC 0.909）は解像度変化に対し極めて頑健である一方、$f_{\text{gas}}$ と $\log\text{sSFR}$ は ~65% カバレッジへ低下するドメインシフト境界を定量化した。

---

## 論文構成（Section Outline）

1. **Section 1: Introduction**
   - 単一スナップショット観測の本質的限界と「合体史復元＝1対多の逆問題」の定式化。
   - 先行研究の整理（FLORAH-Tree 等の DM 順問題、ERGO-ML 等のスカラー逆問題、Tang & Ting 2022 の単一断面グラフ、Mangrove の順問題 GNN）と空白地帯。
   - 本研究の3本柱：(i) 複数赤方偏移の観測量からのバリオン付き合体ツリー生成、(ii) L0〜L4 階段による観測量別情報限界の定量化、(iii) TNG300-1 ゼロショットによる解像度ドメインシフト検証。
2. **Section 2: Data and Pruned Baryonic Merger Tree Representation**
   - TNG100-1（$z=0.0, 0.5, 1.0$, $\log M_* \ge 9.5$, 9,858 銀河）と TNG300-1（480 銀河）の選択条件。
   - 3重リーク防止分割（25 cMpc/$h$ 空間ブロック＋FoF 群独立＋`MainLeafProgenitorID` 重複 144 件除外）。
   - Rodriguez-Gomez+2015 の $t_{\max}$ 定義による剪定合体ツリー（主系列 15 ステップ＋合体枝ノード $\log\mu, f_{\text{gas,sec}}$）。
   - 観測量5階層（L0〜L4）の定義と `stellar_circs.hdf5`（100.0% 結合）の特徴量（Table 1）。
3. **Section 3: Conditional Autoregressive Tree-GNN**
   - 4種有向エッジ付き3層メッセージパッシング Tree-GNN＋FiLM 条件付け＋MDN 確率ヘッド。
   - ルートノードの未観測特徴量ゼロマスクによる階層間リーク防止。
   - 厳密プロパースコア（CRPS Skill）、較正（カバレッジ・PIT）、合体 AUROC の評価指標。
4. **Section 4: Results**
   - **4.1 Posterior Calibration and Tree Fidelity**（Table 2, Fig. 3b, Fig. 4）
   - **4.2 Observable Information Limits Across L0–L4**（Fig. 1: L2 の 2.3倍改善、L3 の長期 $f_{\text{gas}}$ 縮退解消、L4 の 0.50 壁突破）
   - **4.3 Merger-Type Degeneracy and the Kinematic Breakthrough**（Fig. 2, Table 3: L4 による Major merger AUROC 0.883 とスライディング窓の記憶減衰）
   - **4.4 Multi-Redshift Information Horizons**（Fig. 3a: $z=1.0, 0.5, 0.0$ の宇宙論的時間スケール依存）
   - **4.5 Zero-Shot Cross-Validation on TNG300-1**（Table 4, Fig. 5: 解像度頑健量 vs 敏感量の切り分け）
5. **Section 5: Extended Information-Limit Analysis（v2 拡張解析）**
   - **5.1 Continuous Multi-Redshift Conditioning ($0 \le z_{\mathrm{obs}} \le 3$) and Unseen-Redshift Calibration**（Table 5, Fig. 6: 11,659 銀河、未学習 $z=0.20, 1.50, 2.44$ の較正検証）
   - **5.2 Both-Galaxies Wet/Dry Merger Posteriors and Observable Constraints**（Table 6, Fig. 7: 両銀河ガス分率 $f_{\mathrm{gas,pair}}$ に対する SFR・$Z_*$・色・$f_{\mathrm{gas}}$・環境の制約力ラダー）
   - **5.3 Information Limit and Single-Observable Entropy Reduction Maps**（Fig. 8: ルックバック時間×質量比のエントロピー減少量マップと $+Z_*, +R_e, +\mathrm{Env}$ による Minor 合体縮退解消）
   - **5.4 Zero-Shot Cross-Simulation Validation Across Hydrodynamical Physics Models**（Table 7, Fig. 9: CAMELS-SIMBA・CAMELS-Astrid・Illustris-1・TNG300-1 での合体時刻カバレッジ/バイアスと Wet/Dry 較正）
6. **Section 6: Discussion and Limitations**
   - 観測サーベイ設計への示唆（測光/分光 vs 群カタログ vs IFU 面分光）。
   - 限界と今後の課題（観測ノイズ注入、EAGLE 追加およびマルチシミュレーション学習、孫世代分岐の拡張）。
7. **Section 7: Conclusions**
   - コア L0–L4 および v2 4拡張の主要結論の整理。
