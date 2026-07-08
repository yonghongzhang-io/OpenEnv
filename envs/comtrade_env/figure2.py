"""
figure2.py — Publication-quality Figure 2 for ComtradeBench paper.

The GRPO Operating Envelope: three model sizes map three failure modes.

  (a) Qwen-1.5B full-param, 50 iter  → BELOW window: noise-dominated, no learning
  (b) Qwen-3B + LoRA,       15 iter  → INSIDE window: learns then collapses
  (c) Qwen-7B + LoRA,        5 iter  → ABOVE window: saturated, KL=0

Each panel shows reward (left y-axis, linear) and KL divergence (right y-axis,
log scale). The KL trajectory is the key diagnostic: it tells us whether the
policy is moving at all (the central distinction across the three regimes).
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
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# Visual identity per regime
REGIME = {
    "below":  {"color": "#C2410C", "name": "BELOW WINDOW"},   # warm orange
    "inside": {"color": "#0072B2", "name": "INSIDE WINDOW"},  # blue (highlight)
    "above":  {"color": "#525252", "name": "ABOVE WINDOW"},   # gray
}
KL_COLOR = "#9333EA"  # purple — distinct from any regime color


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_7b_metrics(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return data.get("metrics", [])


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(x) < w:
        return x
    pad = np.full(w - 1, x[0])
    padded = np.concatenate([pad, x])
    return np.convolve(padded, np.ones(w) / w, mode="valid")


def add_kl_axis(ax, iters: np.ndarray, kls: np.ndarray,
                show_label: bool = False, max_x: int | None = None):
    """Add a second y-axis showing KL divergence on log scale."""
    ax_kl = ax.twinx()
    # Replace zeros with a small floor so log-scale doesn't break
    kls_plot = np.where(kls <= 0, 1e-7, kls)
    ax_kl.plot(iters, kls_plot, color=KL_COLOR, linewidth=1.0,
               linestyle="-", marker="^", markersize=2.5,
               alpha=0.75, zorder=4, label="KL divergence")
    ax_kl.set_yscale("log")
    ax_kl.set_ylim(1e-7, 1e-1)
    ax_kl.set_yticks([1e-6, 1e-4, 1e-2])
    if show_label:
        ax_kl.set_ylabel("KL divergence (log)", fontsize=9, color=KL_COLOR)
    ax_kl.tick_params(axis="y", labelsize=7, colors=KL_COLOR)
    ax_kl.spines["right"].set_visible(True)
    ax_kl.spines["right"].set_color(KL_COLOR)
    ax_kl.spines["right"].set_linewidth(0.6)
    if max_x:
        ax_kl.set_xlim(0, max_x + 1)
    return ax_kl


def plot_reward(ax, records: list[dict], color: str,
                smooth_window: int = 3,
                max_x: int | None = None,
                connect_gap: bool = False):
    """Plot mean + max reward vs iteration."""
    iters = np.array([r["iteration"] for r in records])
    means = np.array([r["mean_reward"] for r in records])

    # Detect gap in iterations (e.g. 3B has iter 14 → 18)
    if connect_gap and len(iters) > 1:
        gap_mask = np.diff(iters) > 1
        if gap_mask.any():
            gap_idx = int(np.argmax(gap_mask))
            # Plot solid for continuous part
            ax.plot(iters[:gap_idx + 1], means[:gap_idx + 1],
                    color=color, linewidth=0.6, alpha=0.35, zorder=2)
            sm = rolling_mean(means[:gap_idx + 1], smooth_window)
            ax.plot(iters[:gap_idx + 1], sm,
                    color=color, linewidth=1.8,
                    label="mean reward", zorder=3)
            # Dashed connection across gap
            ax.plot([iters[gap_idx], iters[gap_idx + 1]],
                    [means[gap_idx], means[gap_idx + 1]],
                    color=color, linewidth=1.0, linestyle=":",
                    alpha=0.6, zorder=3)
            # The post-gap point
            ax.scatter([iters[gap_idx + 1]], [means[gap_idx + 1]],
                       color=color, s=40, zorder=5, marker="x", linewidths=1.5,
                       label="collapse point")
            return

    # Default: solid plot
    ax.plot(iters, means, color=color, linewidth=0.6, alpha=0.35, zorder=2)
    sm = rolling_mean(means, smooth_window)
    ax.plot(iters, sm, color=color, linewidth=1.8,
            label="mean reward", zorder=3)


def main():
    src = Path(__file__).parent

    rec_1p5b = load_jsonl(src / "grpo_gradient_training.jsonl")
    rec_3b   = load_jsonl(src / "grpo_gradient_training_3b.jsonl")
    rec_7b   = load_7b_metrics(src / "grpo_7b_lora_5iter_saturation.json")

    print(f"Loaded: 1.5B={len(rec_1p5b)} | 3B={len(rec_3b)} | 7B={len(rec_7b)}")

    # ─── Figure: 3 panels side-by-side, generously tall ────────────────────
    fig, axes = plt.subplots(
        1, 3, figsize=(7.5, 3.6),
        gridspec_kw={"width_ratios": [3.0, 1.5, 1.0], "wspace": 0.55},
    )
    ax_a, ax_b, ax_c = axes

    # ═════════════════════ Panel (a): 1.5B BELOW window ═══════════════════
    color_a = REGIME["below"]["color"]
    plot_reward(ax_a, rec_1p5b, color_a, smooth_window=5, max_x=50)

    long_mean = np.mean([r["mean_reward"] for r in rec_1p5b])
    ax_a.axhline(long_mean, color=color_a,
                 linestyle=":", linewidth=0.7, alpha=0.6, zorder=1)
    ax_a.text(48, long_mean + 0.04, f"r̄ = {long_mean:.2f}",
              fontsize=7, ha="right", color=color_a, fontweight="bold")
    # Anchor in axes coordinates (0–1), not data coordinates
    ax_a.text(0.04, 0.04, "no net improvement\nacross 50 iter",
              fontsize=7, color=color_a, transform=ax_a.transAxes,
              style="italic", va="bottom", ha="left")

    ax_a.set_ylim(-0.05, 1.05)
    ax_a.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_xlim(0, 51)
    ax_a.set_xticks([0, 10, 20, 30, 40, 50])
    ax_a.set_xlabel("Iteration", fontsize=9)
    ax_a.set_ylabel("Reward", fontsize=10)
    ax_a.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    ax_a.set_title("(a) Qwen-1.5B (full-param, 50 iter)\nBELOW WINDOW: noise-dominated",
                   fontsize=8.5, fontweight="bold",
                   color=color_a, loc="left", pad=8)

    kls_1p5b = np.array([r.get("kl", 0) for r in rec_1p5b])
    add_kl_axis(ax_a, np.array([r["iteration"] for r in rec_1p5b]),
                kls_1p5b, max_x=50)

    # ═════════════════════ Panel (b): 3B INSIDE window ════════════════════
    color_b = REGIME["inside"]["color"]
    plot_reward(ax_b, rec_3b, color_b, smooth_window=3, max_x=19,
                connect_gap=True)

    # Three phases as shaded background spans
    ax_b.axvspan(0, 2.5, color="#F5F5F5", alpha=0.7, zorder=0)         # warmup
    ax_b.axvspan(2.5, 14.5, color="#E8F4FA", alpha=0.6, zorder=0)      # learning
    ax_b.axvspan(14.5, 19, color="#FFEEEE", alpha=0.7, zorder=0)       # collapse

    # Phase letters at the very top of the plot region
    ax_b.text(1.25, 0.97, "W", fontsize=7, ha="center",
              color="#666666", fontweight="bold")
    ax_b.text(8.5, 0.97, "Learning (KL ↑)", fontsize=7,
              ha="center", color=color_b, fontweight="bold")
    ax_b.text(16.75, 0.97, "X", fontsize=7, ha="center",
              color="#990000", fontweight="bold")

    ax_b.set_ylim(-0.05, 1.05)
    ax_b.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_yticklabels([])  # share with panel (a)
    ax_b.set_xlim(0, 19)
    ax_b.set_xticks([0, 5, 10, 15])
    ax_b.set_xlabel("Iteration", fontsize=9)
    ax_b.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    ax_b.set_title("(b) Qwen-3B + LoRA (15 iter logged)\nINSIDE WINDOW: learns → collapses",
                   fontsize=8.5, fontweight="bold",
                   color=color_b, loc="left", pad=8)

    kls_3b = np.array([r.get("kl", 0) for r in rec_3b])
    add_kl_axis(ax_b, np.array([r["iteration"] for r in rec_3b]),
                kls_3b, max_x=19)

    # ═════════════════════ Panel (c): 7B ABOVE window ═════════════════════
    color_c = REGIME["above"]["color"]
    plot_reward(ax_c, rec_7b, color_c, smooth_window=1, max_x=5)

    ax_c.text(2.5, 0.10, "KL = 0\n(no signal)",
              fontsize=7, color=color_c, style="italic",
              ha="center", va="bottom", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F5F5",
                        edgecolor="#999999", linewidth=0.5))

    ax_c.set_ylim(-0.05, 1.05)
    ax_c.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_c.set_yticklabels([])
    ax_c.set_xlim(0, 6)
    ax_c.set_xticks([0, 2, 4])
    ax_c.set_xlabel("Iteration", fontsize=9)
    ax_c.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    ax_c.set_title("(c) Qwen-7B + LoRA (5 iter)\nABOVE WINDOW: saturated",
                   fontsize=8.5, fontweight="bold",
                   color=color_c, loc="left", pad=8)

    kls_7b = np.array([r.get("kl", 0) for r in rec_7b])
    add_kl_axis(ax_c, np.array([r["iteration"] for r in rec_7b]),
                kls_7b, show_label=True, max_x=5)

    # No suptitle — panel titles carry the regime narrative themselves
    fig.tight_layout()
    fig.savefig(src / "figure2.pdf", bbox_inches="tight")
    fig.savefig(src / "figure2.png", dpi=300, bbox_inches="tight")
    print("\nSaved: figure2.pdf and figure2.png")

    # ─── Summary statistics ──────────────────────────────────────────────
    print("\nSummary:")
    means_1p5b = [r["mean_reward"] for r in rec_1p5b]
    print(f"  1.5B: r̄ = {np.mean(means_1p5b):.3f} ± {np.std(means_1p5b):.3f} "
          f"(50 iter, no net trend)")

    means_3b = [r["mean_reward"] for r in rec_3b]
    print(f"  3B:   warmup r̄ = {means_3b[0]:.3f} → learning r̄ ≈ {np.mean(means_3b[2:-1]):.3f} "
          f"→ collapse {means_3b[-1]:.3f}")

    means_7b = [r["mean_reward"] for r in rec_7b]
    print(f"  7B:   r̄ = {np.mean(means_7b):.3f} ± {np.std(means_7b):.3f} "
          f"(5 iter, saturated, KL=0)")


if __name__ == "__main__":
    main()
