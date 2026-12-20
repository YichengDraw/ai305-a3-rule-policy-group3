"""Regenerate data figures for the V10-to-V27 report from verified repository records.

Usage (from repository root or report/):
    python3 report/make_v27_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORT_DIR = Path(__file__).resolve().parent
REPO = REPORT_DIR.parent
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#475569",
    "text.color": "#1D1D1F",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE_PAPER = "#1D4ED8"
TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
AMBER = "#B45309"
SLATE_DARK = "#1D1D1F"
SLATE = "#475569"
GRID = "#E2E8F0"


def load_bench():
    return json.loads((REPO / "results/course_v1/v26_vs_v27_efficiency_benchmark.json").read_text())


def make_report_evolution_figure():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.05), dpi=300,
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.25},
    )
    fig.patch.set_facecolor("#FFFFFF")

    # (a) Capability progression
    ax1.set_facecolor("#FFFFFF")
    labels = ["Hybrid", "V22", "V23", "V24", "V25", "V26", "V27"]
    tags = ["dove667", "Self-batch", "Calib+seek", "Hough rim", "Reach guard", "Steep yaw", "CAD clear."]
    rates = [84.29, 96.43, 100.0, 99.29, 100.0, 97.14, 100.0]
    counts = ["118/140", "135/140", "140/140", "139/140", "280/280", "136/140", "140/140"]
    x = np.arange(len(labels))

    ax1.axvspan(-0.48, 2.48, color="#F8FAFC", zorder=0)
    ax1.axvspan(2.52, 4.48, color="#F1F5F9", zorder=0)
    ax1.axvspan(4.52, 6.48, color="#EFF6FF", zorder=0)
    ax1.text(1.0, 76.5, "dev140 (s=30k)", ha="center", va="bottom", fontsize=7.7, color="#64748B", fontweight="bold")
    ax1.text(3.5, 76.5, "blind140 (s=50k/70k)", ha="center", va="bottom", fontsize=7.7, color="#64748B", fontweight="bold")
    ax1.text(5.5, 76.5, "official CLI (s=100k)", ha="center", va="bottom", fontsize=7.7, color=BLUE_PAPER, fontweight="bold")

    ax1.grid(axis="y", color=GRID, linewidth=0.75, zorder=1)
    ax1.set_axisbelow(True)
    ax1.plot(x[:3], rates[:3], color=BLUE_PAPER, linewidth=2.3, zorder=3)
    ax1.plot(x[2:4], rates[2:4], color=BLUE_PAPER, linewidth=1.5, linestyle="--", alpha=0.65, zorder=3)
    ax1.plot(x[3:5], rates[3:5], color=BLUE_PAPER, linewidth=2.3, zorder=3)
    ax1.plot(x[4:6], rates[4:6], color=BLUE_PAPER, linewidth=1.5, linestyle="--", alpha=0.65, zorder=3)
    ax1.plot(x[5:7], rates[5:7], color=BLUE_PAPER, linewidth=2.5, zorder=3)

    for i in range(len(x)):
        fc = "#64748B" if i == 0 else BLUE_PAPER
        sz = 80 if i == 6 else 50
        ax1.scatter(x[i], rates[i], s=sz, color=fc, edgecolors="#FFFFFF", linewidth=1.7, zorder=5)

    specs = [
        (0.0,  -1.7, "top",    -4.1),
        (-0.08, 1.4, "bottom",  3.8),
        (0.0,   1.4, "bottom",  3.8),
        (0.0,  -2.2, "top",    -4.6),
        (0.0,   1.4, "bottom",  3.8),
        (0.0,  -2.2, "top",    -4.6),
        (0.0,   1.4, "bottom",  3.8),
    ]
    for i, (dx, dy, va, sub_dy) in enumerate(specs):
        col = BLUE_PAPER if i == 6 else (SLATE if i == 0 else SLATE_DARK)
        ax1.text(x[i] + dx, rates[i] + dy, f"{rates[i]:.1f}%", ha="center", va=va, fontsize=8.5, fontweight="bold", color=col)
        ax1.text(x[i] + dx, rates[i] + sub_dy, counts[i], ha="center", va=va, fontsize=7.2, color="#64748B")

    ax1.text(
        5.50, 85.8, "V27 4-round total:\n558 / 560 (99.6%)",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=BLUE_PAPER,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#FFFFFF", edgecolor=BLUE_PAPER, linewidth=0.95),
        zorder=6,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{l}\n{t}" for l, t in zip(labels, tags)], fontsize=7.5, linespacing=1.22)
    ax1.set_ylim(75.2, 108.5)
    ax1.set_xlim(-0.55, 6.55)
    ax1.set_yticks([80, 85, 90, 95, 100])
    ax1.set_yticklabels(["80%", "85%", "90%", "95%", "100%"], fontsize=8.3)
    ax1.set_ylabel("Official Episode Success (%)", fontsize=8.8, color=SLATE)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Capability Progression Across 18-Task course-v1 Suites", loc="left", fontsize=10.3, fontweight="bold", color=SLATE_DARK, pad=8)

    # (b) CPU decision latency progression
    ax2.set_facecolor("#FFFFFF")
    elabels = ["V10\n(2x10)", "V10-R4\n(2x10)", "V22 Base\n(eager)", "V22-V26\n(gated)", "V27\n(fast v6)"]
    ex = np.arange(len(elabels))
    ax2.grid(axis="y", color=GRID, linewidth=0.75, zorder=1)
    ax2.set_axisbelow(True)
    ax2.axvspan(-0.55, 1.50, color="#F8FAFC", zorder=0)
    ax2.axvline(1.50, color="#CBD5E1", linestyle=":", linewidth=1.2, zorder=2)
    ax2.text(0.48, 2250, "Legacy (4-thr)", ha="center", va="top", fontsize=7.7, color="#64748B", fontweight="bold")
    ax2.text(3.05, 2250, "Course-v1 (1-thr CPU)", ha="center", va="top", fontsize=7.7, color=BLUE_PAPER, fontweight="bold")

    ax2.bar([0, 1], [236.7, 125.1], width=0.50, color=["#B0B5BC", "#94A3B8"], edgecolor="#FFFFFF", hatch="///", zorder=3)
    w = 0.34
    ax2.bar([2 - w/2, 3 - w/2, 4 - w/2], [584.5, 23.1, 1.48], width=w,
            color=["#64748B", "#60A5FA", BLUE_PAPER], edgecolor="none", zorder=3, label="Mean all-step latency")
    ax2.bar([2 + w/2, 3 + w/2, 4 + w/2], [570.4, 10.07, 0.025], width=w,
            color=TEAL_LIGHT, edgecolor="none", zorder=3, label="Motion-phase mean (~80% steps)")

    ax2.axhline(50.0, color=AMBER, linestyle="--", linewidth=1.25, zorder=4)
    ax2.text(4.48, 59.0, "20 Hz (50 ms)", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=AMBER)

    ax2.text(0, 236.7 * 1.24, "236.7", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=SLATE)
    ax2.text(1, 125.1 * 1.24, "125.1", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=SLATE)
    ax2.text(2.0, 584.5 * 1.22, "584.5 / 570.4", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=SLATE_DARK)
    ax2.text(3 - w/2, 23.1 * 1.24, "23.1", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=SLATE_DARK)
    ax2.text(3 + w/2 + 0.03, 10.07 * 1.24, "10.1", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TEAL)
    ax2.text(4 - w/2, 1.48 * 1.28, "1.48", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=BLUE_PAPER)
    ax2.text(4 + w/2 + 0.04, 0.025 * 1.38, "0.025", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=TEAL)

    ax2.text(
        4.05, 13.8, "395x vs V22 base\n408x motion vs V26",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=BLUE_PAPER,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=BLUE_PAPER, linewidth=0.9),
        zorder=6,
    )
    ax2.set_yscale("log")
    ax2.set_ylim(0.01, 3500)
    ax2.set_xlim(-0.55, 4.74)
    ax2.set_xticks(ex)
    ax2.set_xticklabels(elabels, fontsize=7.8, linespacing=1.18)
    ax2.set_yticks([0.025, 0.1, 1, 10, 50, 100, 500])
    ax2.set_yticklabels(["0.025", "0.1", "1", "10", "50", "100", "500"], fontsize=8.1)
    ax2.set_ylabel("Latency per Decision (ms, log scale)", fontsize=8.8, color=SLATE)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.96)
    ax2.set_title("(b) CPU Decision Latency Progression (Log Scale)", loc="left", fontsize=10.3, fontweight="bold", color=SLATE_DARK, pad=8)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.89, bottom=0.17)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig_v10_to_v27_evolution.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


def make_report_v26_v27_scenes_figure():
    bench = load_bench()
    pairs = bench["pairs"]
    names = ["2x5\nbasic", "2x5\nadv", "2x10\nbasic", "2x10\nadv", "rotated\ntarget", "sparse\nexact-10"]
    v26_steps = [p["v26"]["steps"] for p in pairs]
    v27_steps = [p["v27"]["steps"] for p in pairs]
    v26_sim = [p["v26"]["sim_s"] for p in pairs]
    v26_pol = [p["v26"]["policy_total_s"] for p in pairs]
    v27_sim = [p["v27"]["sim_s"] for p in pairs]
    v27_pol = [p["v27"]["policy_total_s"] for p in pairs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.65), dpi=300, gridspec_kw={"wspace": 0.25})
    fig.patch.set_facecolor("#FFFFFF")
    y = np.arange(len(names))
    h = 0.36

    ax1.grid(axis="x", color=GRID, linewidth=0.75, zorder=1)
    ax1.set_axisbelow(True)
    ax1.barh(y - h / 2, v26_steps, height=h, color="#94A3B8", label="V26 (total: 10,624)", zorder=3)
    ax1.barh(y + h / 2, v27_steps, height=h, color=BLUE_PAPER, label="V27 (total: 3,633; 2.92x fewer)", zorder=3)
    for i in range(len(names)):
        ratio = pairs[i]["speedup"]["step_reduction_x"]
        ax1.text(v26_steps[i] + 55, y[i] - h / 2, f"{v26_steps[i]:,}", va="center", ha="left", fontsize=7.8, color="#475569")
        ax1.text(v27_steps[i] + 55, y[i] + h / 2, f"{v27_steps[i]:,} ({ratio:.2f}x)", va="center", ha="left", fontsize=7.8, fontweight="bold", color=BLUE_PAPER)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 4250)
    ax1.set_xlabel("Control Steps to Official Success", fontsize=8.6, color=SLATE)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.set_title("(a) Control Steps per Matched Scene (s=100000)", loc="left", fontsize=10.1, fontweight="bold", color=SLATE_DARK, pad=8)

    ax2.grid(axis="x", color=GRID, linewidth=0.75, zorder=1)
    ax2.set_axisbelow(True)
    ax2.barh(y - h / 2, v26_sim, height=h, color="#CBD5E1", label="V26 Sim + EGL Render", zorder=3)
    ax2.barh(y - h / 2, v26_pol, left=v26_sim, height=h, color=AMBER, label="V26 Policy CPU (245.4 s; 17.3%)", zorder=3)
    ax2.barh(y + h / 2, v27_sim, height=h, color="#93C5FD", label="V27 Sim + EGL Render", zorder=3)
    ax2.barh(y + h / 2, v27_pol, left=v27_sim, height=h, color=BLUE_PAPER, label="V27 Policy CPU (5.38 s; 1.18%)", zorder=3)
    for i in range(len(names)):
        w26 = pairs[i]["v26"]["wall_s"]
        w27 = pairs[i]["v27"]["wall_s"]
        sp = pairs[i]["speedup"]["e2e_wall_x"]
        ax2.text(w26 + 6, y[i] - h / 2, f"{w26:.0f}s", va="center", ha="left", fontsize=7.8, color="#475569")
        ax2.text(w27 + 6, y[i] + h / 2, f"{w27:.0f}s ({sp:.2f}x)", va="center", ha="left", fontsize=7.8, fontweight="bold", color=BLUE_PAPER)

    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 455)
    ax2.set_xlabel("End-to-End Wall Time (seconds)", fontsize=8.6, color=SLATE)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax2.set_title("(b) End-to-End Wall Time Breakdown (1,418 s to 455 s)", loc="left", fontsize=10.1, fontweight="bold", color=SLATE_DARK, pad=8)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.17)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig_v26_vs_v27_scenes.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


def make_clean_v5_v10_milestones():
    history = json.loads((REPO / "results/history/formal_history_summary.json").read_text())
    rounds = ["13000", "15000", "16000", "17000", "19000", "24000"]
    seq = [next(v for v in history["versions"] if v["version"] == f"v{i+5}" and v["round"] == rounds[i]) for i in range(6)]
    comp = [round(v["completion"] * 100, 1) for v in seq]
    succ = [round(v["success_rate"] * 100, 1) for v in seq]
    assert comp == [46.8, 74.6, 67.4, 81.2, 88.1, 98.4]
    assert succ == [14.2, 48.3, 33.3, 50.8, 75.0, 95.8]

    fig, ax = plt.subplots(figsize=(10.2, 3.25), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    x = np.arange(6)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=1)
    ax.set_axisbelow(True)
    ax.plot(x, comp, color=BLUE_PAPER, marker="o", markersize=6.8, linewidth=2.4,
            markeredgecolor="#FFFFFF", markeredgewidth=1.4, label="Mean Completion (%)", zorder=4)
    ax.plot(x, succ, color=TEAL, marker="s", markersize=6.4, linewidth=2.4,
            markeredgecolor="#FFFFFF", markeredgewidth=1.4, label="Official Success (%)", zorder=4)
    for i in range(6):
        ax.text(x[i], comp[i] + 3.2, f"{comp[i]:.1f}%", ha="center", va="bottom", fontsize=8.7, fontweight="bold", color=BLUE_PAPER)
        ax.text(x[i], succ[i] - 4.2, f"{succ[i]:.1f}%", ha="center", va="top", fontsize=8.7, fontweight="bold", color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels([f"V{i+5}\n(s={r})" for i, r in enumerate(rounds)], fontsize=8.6)
    ax.set_ylim(0, 113)
    ax.set_xlim(-0.35, 5.35)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.set_title("Frozen Legacy Milestones (V5 to V10, 120 Episodes Each)", loc="left", fontsize=10.5, fontweight="bold", color=SLATE_DARK, pad=8)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.17)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"milestones.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    make_report_evolution_figure()
    make_report_v26_v27_scenes_figure()
    make_clean_v5_v10_milestones()
    print("Regenerated V27 report figures cleanly.")
