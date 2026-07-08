"""
figure1_schematic.py — Nature-style system schematic for ComtradeBench.

Four-stage horizontal flow:
  (a) Mock API + tasks  →  (b) Agent + MCP tools  →  (c) Scoring  →  (d) Use modes

Visual conventions (Nature style):
  - Sans-serif typography (Helvetica/Arial via DejaVu Sans fallback)
  - Muted color tints per stage (no 3D, no shadows)
  - Generous whitespace
  - Stage boxes with rounded corners
  - Thick arrows with single arrowhead between stages
  - Panel labels (a)(b)(c)(d) bold in upper-left
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
})


# Nature-friendly muted palette
COLOR = {
    "env":    {"fill": "#E8F0F8", "edge": "#2E5C8A", "title": "#1E3A5F"},  # cool blue
    "agent":  {"fill": "#FCF0E0", "edge": "#C28840", "title": "#8B5E1F"},  # warm orange
    "judge":  {"fill": "#EFEFEF", "edge": "#666666", "title": "#333333"},  # neutral gray
    "use":    {"fill": "#E6F2EA", "edge": "#3E8E5C", "title": "#1F5C36"},  # muted green
}

ARROW_COLOR = "#444444"


def add_box(ax, x, y, w, h, color_key, panel_label, title, body_lines,
            body_fontsize=7.5, title_fontsize=8.5):
    """Add a stage box with panel label, title, and bullet/text body."""
    c = COLOR[color_key]
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        linewidth=1.2,
        edgecolor=c["edge"],
        facecolor=c["fill"],
        zorder=2,
    )
    ax.add_patch(box)

    # Panel label (a)(b)(c)(d) — bold, OUTSIDE the box, upper-left
    ax.text(x - 0.005, y + h + 0.025, panel_label,
            fontsize=13, fontweight="bold",
            color="#0F0F0F", ha="left", va="bottom", zorder=3)

    # Title — bold, inside the box at the top, centered
    ax.text(x + w / 2, y + h - 0.030, title,
            fontsize=title_fontsize, fontweight="bold",
            color=c["title"], ha="center", va="top", zorder=3)

    # Subtle divider line under title
    ax.plot([x + 0.02, x + w - 0.02],
            [y + h - 0.075, y + h - 0.075],
            color=c["edge"], linewidth=0.6, alpha=0.4, zorder=3)

    # Body text — indented bullets/lines
    y_cursor = y + h - 0.110
    for line in body_lines:
        ax.text(x + 0.018, y_cursor, line,
                fontsize=body_fontsize, color="#1A1A1A",
                ha="left", va="top", zorder=3,
                family="sans-serif")
        y_cursor -= 0.044


def add_arrow(ax, x_start, y_start, x_end, y_end,
              label=None, label_offset_y=0.025):
    """Add a clean directional arrow between stages."""
    arrow = FancyArrowPatch(
        (x_start, y_start), (x_end, y_end),
        arrowstyle="-|>", mutation_scale=14,
        linewidth=1.5, color=ARROW_COLOR,
        zorder=4,
    )
    ax.add_patch(arrow)
    if label:
        mid_x = (x_start + x_end) / 2
        mid_y = (y_start + y_end) / 2 + label_offset_y
        ax.text(mid_x, mid_y, label,
                fontsize=7, color="#444444", style="italic",
                ha="center", va="bottom", zorder=5,
                bbox=dict(boxstyle="round,pad=0.18",
                          facecolor="white", edgecolor="none"))


def main():
    src = Path(__file__).parent

    # Canvas: Nature double-column ≈ 7.2"; add height for breathing room.
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])

    # ─── Layout: 4 boxes in a row, narrower gaps ───────────────────────────
    box_w = 0.20
    box_h = 0.72
    box_y = 0.14
    gap   = 0.0167
    x_a   = 0.025
    x_b   = x_a + box_w + gap + 0.030  # extra room for arrow label
    x_c   = x_b + box_w + gap + 0.030
    x_d   = x_c + box_w + gap + 0.030

    # ─── (a) Mock environment + tasks ──────────────────────────────────────
    add_box(ax, x_a, box_y, box_w, box_h, "env",
            "(a)", "Mock UN Comtrade API",
            ["9 tasks (T1–T9):",
             "  T1–T3  baseline + dedup",
             "  T4–T7  rate-limit, 500,",
             "             drift, totals trap",
             "  T8     mixed faults",
             "  T9     adaptive adversary",
             "",
             "Stateless mock service",
             "Seeded reproducibility"])

    # ─── (b) Agent + MCP tools ─────────────────────────────────────────────
    add_box(ax, x_b, box_y, box_w, box_h, "agent",
            "(b)", "LLM Agent + MCP Tools",
            ["3 MCP tools:",
             "  get_task_info()",
             "  fetch_page(p, size)",
             "  submit_results(...)",
             "",
             "Agentic loop:",
             "  observe -> think ->",
             "  act -> repeat",
             "",
             "Budget: 100 requests"])

    # ─── (c) Scoring + governance ──────────────────────────────────────────
    add_box(ax, x_c, box_y, box_w, box_h, "judge",
            "(c)", "6-Dim Judge + Gates",
            ["Score 0-100 (reward in [0,1]):",
             "  Correctness        30",
             "  Completeness     15",
             "  Robustness         15",
             "  Efficiency           15",
             "  Data quality      15",
             "  Observability    10",
             "",
             "Anti-gaming gates:",
             "  corr<70% -> cap eff/obs"])

    # ─── (d) Two use modes ─────────────────────────────────────────────────
    add_box(ax, x_d, box_y, box_w, box_h, "use",
            "(d)", "Evaluation & Training",
            ["Zero-shot eval:",
             "  Claude / GPT-5 / Kimi",
             "  Llama-70B / Qwen-7B",
             "  (Fig. 2)",
             "",
             "GRPO RL training:",
             "  Qwen 1.5B / 3B / 7B",
             "  (Fig. 3)",
             ""])

    # ─── Arrows between stages ─────────────────────────────────────────────
    y_arrow = box_y + box_h / 2
    add_arrow(ax, x_a + box_w, y_arrow, x_b, y_arrow,
              label="observation")
    add_arrow(ax, x_b + box_w, y_arrow, x_c, y_arrow,
              label="submission")
    add_arrow(ax, x_c + box_w, y_arrow, x_d, y_arrow,
              label="reward")

    # ─── Title strip at top ────────────────────────────────────────────────
    fig.text(0.5, 0.96,
             "ComtradeBench — A benchmark and training environment "
             "for adversarial LLM tool-use",
             fontsize=10, fontweight="bold", ha="center", va="top",
             color="#0F0F0F")
    fig.text(0.5, 0.92,
             "Agent fetches paginated UN-Comtrade-like data through 3 MCP tools "
             "under 6 synthetic fault modes; outputs are scored on 6 dimensions "
             "with anti-gaming gates.",
             fontsize=8, ha="center", va="top",
             color="#444444", style="italic")

    # ─── Footer credits (optional) ─────────────────────────────────────────
    fig.text(0.5, 0.04,
             "OpenEnv-native · Hugging Face Space + GitHub · "
             "2nd place, AgentX-AgentBeats Phase 2 OpenEnv Track",
             fontsize=7, ha="center", va="bottom",
             color="#777777", style="italic")

    # Save outputs
    fig.savefig(src / "figure1_schematic.pdf", bbox_inches="tight")
    fig.savefig(src / "figure1_schematic.png", dpi=300, bbox_inches="tight")
    print(f"Saved: figure1_schematic.pdf and figure1_schematic.png")


if __name__ == "__main__":
    main()
