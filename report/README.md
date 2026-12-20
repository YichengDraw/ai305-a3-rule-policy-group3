# Group 3 research report — V1–V10, A1, V22–V27, and Interactive Studio

**Latest Full PDF (V1–V27 & Studio):** [Group3_Report.pdf](Group3_Report.pdf)  
**Legacy V1–V10 + A1 Archive PDF:** [group3_rule_policy_v10.pdf](group3_rule_policy_v10.pdf)

**Authors:** Yicheng Zhao, Sihua Zhang, Ruilin Gao (Group 3).

The two-column paper covers:
- **Figure 1 (`figures/fig1_v27_architecture.png`)**: Full closed-loop V27 dual-path public-observation architecture (`Phase Gate`, `Vision & Planning Path`, `Latched Plan & Pose Cache`, `Scalar Motion Fast Path`).
- **Sections 1–7**: Legacy `0729068` V1–V10 advisor–executor loop, A1 development regression, and V10-vs-SmolVLA computation latency study.
- **Section 8 (`10_course.tex`)**: Intermediate capability and efficiency progression from V10 through V22–V26 to V27 (`figures/fig_v10_to_v27_evolution.pdf`, Table 6), official `course-v1` 4×140 results (558/560, 99.6%, plus 140/140 package check), and per-scene V26-vs-V27 step/wall-time analysis (`figures/fig_v26_vs_v27_scenes.pdf`).
- **Section 9**: Interactive Studio perturbation and flat-cookie recovery experiments.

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
