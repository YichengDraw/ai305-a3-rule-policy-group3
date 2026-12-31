# Group 3 technical report — explicit rule-based dual-arm cookie-packing policy

**Latest Full PDF (9-page main paper + 4-page appendix):** [Group3_Report.pdf](Group3_Report.pdf)  
**Legacy V1–V10 + A1 Archive PDF:** [group3_rule_policy_v10.pdf](group3_rule_policy_v10.pdf)

**Authors:** Yicheng Zhao, Sihua Zhang, Ruilin Gao (Group 3).

The report presents our explicit, public-observation rule-based policy and its iterative agent-assisted evolution:
- **Section 1 & Figure 1 (`figures/fig1_v27_architecture.png`)**: Final dual-path rule-based architecture (Public Sensors → Phase Gate → Vision & Rule Planning ~20% vs. Fast Geometric Motion ~80%, 0.025 ms).
- **Sections 2–3**: The AI advisor–executor workflow and the four core lessons from V1–V10.
- **Section 4 (`10_course.tex`)**: Full V10→V27 capability and efficiency progression (`figures/fig_v10_to_v27_evolution.pdf`, Table 1), official 4×140 benchmark results (558/560, 99.6%, plus 140/140 package audit), and per-scene runtime breakdown (`figures/fig_v26_vs_v27_scenes.pdf`).
- **Section 5**: Interactive Studio live perturbations and two-stage flat-cookie recovery.
- **Appendices A–D**: Archived V5–V10 matched tables, V10/A1 per-cell records, V10-vs-SmolVLA replay latency study, and reproducibility guide.

**Read in this order:** the PDF; [final code](../frozen_policy_v10/); [historical versions](../history/README.md); [first test](../results/v10_official_grid_summary.json); [independent replication](../results/retest/README.md). The public assignment's source column 1 is used in both numerical headline tables.

## Rebuilding the paper

The editable LaTeX entrypoint is `main.tex`; the content is in `sections/*.tex`. Figures are included as PNG files under `figures/`. Run either of the following from the `report/` folder with a standard TeX Live installation:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Or use `tectonic main.tex`. The optional `make_figures.py` generates the three original diagrams from the saved history table (requires Pillow); `build_evidence_tables.py` reconstructs the appendix table from `results/history/formal_history_summary.json`.

For result integrity, use `python3 scripts/verify_release.py` and `python3 scripts/verify_retest.py` from the repository root. Neither command runs a simulator.

## Computation timing update

The added timing section compares full native calls on two continuous recorded workloads (CPU V10 vs CUDA teacher SmolVLA), explains new-block vs queue costs, and discloses replay differences. See [timing evidence](../results/latency/README.md). Run `python3 scripts/verify_latency.py` from the repository root to independently recompute the added table.

## A1 development update / A1 开发回归更新

The updated PDF adds a separate A1 section, the 240 previously seen paired episodes, method-equivalence and retry disclosure, and the completed W1b auxiliary comparison. A1 pooled completion is 98.25%, official success is 231/240 (96.25%). These are not independent A1 holdouts; frozen V10 remains the formal submission. [Full evidence](../results/a1_regression_20261110/README.md). Verify with `python3 scripts/verify_a1.py`. The report now uses the standard Latin Modern font package (`lmodern`).
