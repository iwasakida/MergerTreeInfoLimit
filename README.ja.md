# MergerTreeInfoLimit（日本語版 README）

**条件付き Tree-GNN によるバリオン付き銀河合体ツリーの生成と「観測量の情報限界（縮退）」の可視化**

**[論文 PDF を開く (manuscript.pdf)](paper/manuscript.pdf)** · [English README](README.md) · [LaTeX ソース](paper/manuscript.tex) · [日本語要旨・章立て](paper/OUTLINE_JA.md) · [詳細実験レポート](results/SUMMARY_REPORT.md) · [研究計画](RESEARCH_PLAN.md)

---

## 研究概要
個々の銀河は宇宙史の単一スナップショットでしか観測できないため、観測量から過去の合体史を復元する問題は本質的に「1対多（縮退）」の逆問題です。本研究では、任意の赤方偏移 $z_{\text{obs}} \in \{0.0, 0.5, 1.0\}$ における銀河観測量から、過去 7 Gyr の **バリオン付き剪定合体ツリー**（主系列の $\Delta\log M_*, f_{\text{gas}}, \log\text{sSFR}, \log Z_*$ 軌道＋質量比 $\mu \ge 0.05$ の Wet/Dry 合体枝）の事後分布 $p(T \mid x_{\text{obs}})$ を直接生成する自己回帰型 **Conditional Tree-GNN** を構築しました。

IllustrisTNG **TNG100-1 の 9,858 銀河**（空間ブロック・FoF 群・スナップショット間系譜の3重リーク防止分割、独立テスト 1,438 銀河）および **TNG300-1 の 480 銀河**（ゼロショット・クロス検証）を用いて、観測量5階層（L0〜L4）ごとの情報限界を定量化しました。

## 主な結果
- **事後較正・再現性**: 全5階層で 80% 信用区間カバレッジ 79–84% を達成し、合体率・Major/Wet 比率・形成時間 $t_{50}$ を高精度に再現。
- **L2（星種族・構造・色・ガス比）**: 基本量 L1（$z, M_*, \text{sSFR}$）に対し、質量成長史 $\Delta\log M_*$ の CRPS Skill を **2.3倍**（0.213→0.489）へ引き上げ、$t_{50}$ の CRPS を Prior 比 **-42%** 削減。
- **L3（周辺環境）**: $t_{\text{lb}} \ge 4\,\text{Gyr}$ の長期ガス剥離・保持史の縮退を特異的に解消（$f_{\text{gas}}$ Skill `+0.04–0.05`）。
- **L4（恒星運動学・3D形状）**: **Major merger（$\mu \ge 0.25$）の識別 AUROC を全時間窓で単独トップ**へ押し上げ（直近 0–1 Gyr で 0.834→**0.883**、Prior 比 +0.275）、質量成長史でも CRPS Skill 0.50 の壁を突破（**0.518**）。
- **TNG300-1 ゼロショット検証**: 解像度が 8 倍粗い別ボックスでも $\Delta\log M_*$（80% カバレッジ **80.4%**）・$t_{50}$（CRPS **0.324 Gyr**）・Major merger（0–2 Gyr AUROC **0.909**）は極めて頑健に転移する一方、$f_{\text{gas}}$・$\log\text{sSFR}$ は ~65% へ低下する解像度ドメインシフト境界を特定。
