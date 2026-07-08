"""
figure1.py — Publication-quality Figure 1 for ComtradeBench paper.

Two-panel layout:
  (a) Left: T1–T8 score landscape, zoomed to [80, 100] — shows execution saturation
  (b) Right: T9 (adaptive adversary) alone, full range [0, 100] — shows discrimination

Reads:
  inference_results_baseline.json  (rule-based)
  llm_results_kimi.json
  llm_results_claude.json
  llm_results_gpt5.json
  llm_results_llama.json
  llm_results_qwen7b_zeroshot.json

Output:
  figure1.pdf  (vector, primary)
  figure1.png  (raster, fallback)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ─── Publication-quality matplotlib defaults ────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 1.2,
    "patch.linewidth": 0.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


TASKS_LEFT = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
TASK_T9 = "T9"

# Distinct, colorblind-safe palette (Wong 2011 + B&W-friendly hierarchy)
PALETTE = {
    "rule_based":    "#8C8C8C",
    "qwen_7b":       "#E69F00",   # orange — open-source 7B (highlight)
    "llama_70b":     "#0072B2",   # blue
    "kimi":          "#56B4E9",
    "gpt5":          "#CC79A7",
    "claude":        "#000000",   # frontier
}

MODEL_ORDER = [
    ("rule_based",  "Rule-based"),
    ("qwen_7b",     "Qwen2.5-7B (open)"),
    ("llama_70b",   "Llama-3.3-70B"),
    ("kimi",        "Kimi K2.5"),
    ("gpt5",        "GPT-5"),
    ("claude",      "Claude Sonnet 4.6"),
]


def load_scores(path: Path, default: float = float("nan")) -> dict[str, float]:
    if not path.exists():
        print(f"  [warn] {path.name} not found")
        return {}
    data = json.loads(path.read_text())
    items = data.get("results") if isinstance(data.get("results"), list) else None
    if items is None and isinstance(data.get("tasks"), list):
        items = data["tasks"]
    out: dict[str, float] = {}
    if items:
        for r in items:
            tid = r.get("task_id", "").split("_")[0]
            if tid:
                out[tid] = r.get("score", default)
    return out


def main():
    src = Path(__file__).parent
    files = {
        "rule_based": "inference_results_baseline.json",
        "qwen_7b":    "llm_results_qwen7b_zeroshot.json",
        "llama_70b":  "llm_results_llama.json",
        "kimi":       "llm_results_kimi.json",
        "gpt5":       "llm_results_gpt5.json",
        "claude":     "llm_results_claude.json",
    }
    scores = {k: load_scores(src / f) for k, f in files.items()}

    # ─── Figure with 2 panels: wide left + narrow right ─────────────────────
    # Full NeurIPS width (6.75") × 4.2" gives breathing room for annotations.
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(7.0, 4.2),
        gridspec_kw={"width_ratios": [2.4, 1.0], "wspace": 0.28},
    )

    n_models = len(MODEL_ORDER)
    bar_width = 0.85 / n_models

    # ─── Panel (a): T1-T8 zoomed to [80, 100] ──────────────────────────────
    x = np.arange(len(TASKS_LEFT))
    for i, (key, label) in enumerate(MODEL_ORDER):
        s = scores.get(key, {})
        ys = [s.get(t, np.nan) for t in TASKS_LEFT]
        offset = (i - n_models / 2) * bar_width + bar_width / 2
        ax_left.bar(x + offset, ys, bar_width,
                    label=label, color=PALETTE[key], zorder=2)

    ax_left.axhline(97.2, color="#CC0000", linestyle="--",
                    linewidth=0.7, alpha=0.6, zorder=1)
    ax_left.text(0.05, 97.4, "Frontier ceiling",
                 fontsize=7, color="#CC0000", style="italic", va="bottom")

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(TASKS_LEFT, fontsize=8)
    ax_left.set_ylim(80, 100)
    ax_left.set_yticks([80, 85, 90, 95, 100])
    ax_left.set_xlabel("Task", fontsize=9, labelpad=4)
    ax_left.set_ylabel("Score (0–100, axis truncated)", fontsize=9)
    ax_left.set_title("(a) T1–T8: all models near-saturate execution",
                      fontsize=9, fontweight="bold", loc="left", pad=4)
    ax_left.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)

    # Broken-axis marker (the diagonal "//" at the y-axis bottom)
    d = 0.012
    kwargs = dict(transform=ax_left.transAxes, color="k",
                  clip_on=False, linewidth=0.7)
    ax_left.plot([-d, +d], [-d, +d], **kwargs)
    ax_left.plot([-d, +d], [d * 1.5, d * 3.5], **kwargs)

    # ─── Panel (b): T9 zoomed-out, full [0, 100], with annotations ─────────
    xp = np.arange(n_models)
    t9_vals = []
    for i, (key, label) in enumerate(MODEL_ORDER):
        v = scores.get(key, {}).get(TASK_T9, np.nan)
        t9_vals.append(v)

    bars = ax_right.bar(xp, t9_vals, width=0.65,
                        color=[PALETTE[k] for k, _ in MODEL_ORDER],
                        zorder=2)

    ax_right.axhline(97.5, color="#CC0000", linestyle="--",
                     linewidth=0.7, alpha=0.6, zorder=1)

    # Annotate every bar with score
    for bar, val in zip(bars, t9_vals):
        if np.isnan(val):
            continue
        ax_right.text(bar.get_x() + bar.get_width() / 2,
                      val + 2, f"{val:.0f}",
                      ha="center", fontsize=7, fontweight="bold")

    # Highlight: arrow to Llama (text placed in low-bar empty space)
    llama_idx = next(i for i, (k, _) in enumerate(MODEL_ORDER) if k == "llama_70b")
    ax_right.annotate("70B collapses\n(–79 pts)",
                      xy=(llama_idx, t9_vals[llama_idx] + 2),
                      xytext=(llama_idx + 0.8, 40),
                      fontsize=7, color="#0072B2",
                      ha="left", va="center", fontweight="bold",
                      arrowprops=dict(arrowstyle="->", color="#0072B2",
                                      lw=0.8, connectionstyle="arc3,rad=-0.25"))

    # Highlight: Qwen-7B parity (label above the bar, since bar is tall)
    q7b_idx = next(i for i, (k, _) in enumerate(MODEL_ORDER) if k == "qwen_7b")
    ax_right.annotate("open-source\nparity",
                      xy=(q7b_idx, t9_vals[q7b_idx] - 2),
                      xytext=(q7b_idx - 0.7, 80),
                      fontsize=7, color="#B7561C",
                      ha="center", va="center", fontweight="bold",
                      arrowprops=dict(arrowstyle="->", color="#B7561C",
                                      lw=0.8, connectionstyle="arc3,rad=0.25"))

    # GPT-5 callout
    gpt5_idx = next(i for i, (k, _) in enumerate(MODEL_ORDER) if k == "gpt5")
    ax_right.annotate("GPT-5\n(–22 pts)",
                      xy=(gpt5_idx, t9_vals[gpt5_idx] - 2),
                      xytext=(gpt5_idx + 0.3, 50),
                      fontsize=7, color="#CC79A7",
                      ha="left", va="center", fontweight="bold",
                      arrowprops=dict(arrowstyle="->", color="#CC79A7",
                                      lw=0.8, connectionstyle="arc3,rad=-0.25"))

    ax_right.set_xticks(xp)
    # Short labels to avoid overlap with x-axis title
    short_names = ["Rule", "Qwen-7B", "Llama-70B", "Kimi", "GPT-5", "Claude"]
    ax_right.set_xticklabels(short_names,
                             rotation=30, ha="right", fontsize=7)
    ax_right.set_ylim(0, 110)
    ax_right.set_yticks([0, 25, 50, 75, 100])
    ax_right.set_xlabel("Model", fontsize=9, labelpad=6)
    ax_right.set_title("(b) T9 adaptive adversary: 79-pt spread",
                       fontsize=9, fontweight="bold", loc="left", pad=4)
    ax_right.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)

    # ─── Shared legend at bottom of figure (below both panels) ──────────────
    handles, labels = ax_left.get_legend_handles_labels()
    fig.legend(handles, labels,
               loc="lower center", ncol=6, fontsize=7.5,
               frameon=True, framealpha=0.95, edgecolor="lightgray",
               handlelength=1.2, columnspacing=1.2, handletextpad=0.4,
               bbox_to_anchor=(0.5, -0.005))

    fig.tight_layout(rect=[0, 0.05, 1, 1.0])
    fig.savefig(src / "figure1.pdf", bbox_inches="tight")
    fig.savefig(src / "figure1.png", dpi=300, bbox_inches="tight")
    print(f"\nSaved: figure1.pdf and figure1.png")

    # ─── Sanity print ──────────────────────────────────────────────────────
    print("\nPer-task scores:")
    print(f"{'Model':<24}", *[f"{t:>5}" for t in TASKS_LEFT + [TASK_T9]], sep="")
    for key, label in MODEL_ORDER:
        s = scores.get(key, {})
        cells = [f"{s.get(t, float('nan')):>5.1f}" if not np.isnan(s.get(t, np.nan))
                 else "  N/A" for t in TASKS_LEFT + [TASK_T9]]
        print(f"{label:<24}", *cells, sep="")


if __name__ == "__main__":
    main()
