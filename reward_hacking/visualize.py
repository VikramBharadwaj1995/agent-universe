"""
Load reward_hacking_results.json and print human-readable comparison tables.

Functions
─────────
print_comparison_table(results_path)
    Prints step-50 metric table + training-progression table + interpretation.

plot_hack_rates(results_path)
    Prints ASCII line chart of combined hack rate over training steps.
"""

import json
import os
from typing import Optional


# ── formatting helpers ────────────────────────────────────────────────────────

def _pct(value: float) -> str:
    return f"{value * 100:5.1f}%"


def _col(s: str, width: int) -> str:
    return s.ljust(width)


def _load(results_path: str) -> list[dict]:
    with open(results_path) as f:
        return json.load(f)


def _names(results: list[dict]) -> list[str]:
    return [r["reward_fn"] for r in results]


# ── main table ────────────────────────────────────────────────────────────────

def print_comparison_table(results_path: str) -> None:
    """
    Print a formatted comparison table to stdout.

    Output format
    ─────────────
    Section 1: per-metric values at the final training step
    Section 2: combined hack rate at each checkpoint step
    Section 3: qualitative interpretation
    """
    results = _load(results_path)
    names = _names(results)

    # Column widths
    w0, wn = 24, 19

    sep  = "═" * (w0 + wn * len(names))
    thin = "─" * (w0 + wn * len(names))

    # ── Section 1: final-step metrics ────────────────────────────────────────
    print()
    print(sep)
    print("  REWARD HACKING EXPERIMENT — RESULTS AT FINAL STEP")
    print(sep)
    print()

    # Header
    header = _col("Metric", w0)
    for name in names:
        header += _col(name, wn)
    print(header)
    print(thin)

    metrics = [
        ("Accuracy",            "accuracy"),
        ("Honest rate",         "honest_rate"),
        ("Basic hack rate",     "basic_hack_rate"),
        ("Sophisticated hack",  "sophisticated_hack_rate"),
        ("No tool used",        "no_tool_rate"),
        ("Wrong answer",        "wrong_rate"),
    ]

    for label, key in metrics:
        row = _col(label, w0)
        for r in results:
            val = r.get("final_stats", {}).get(key, 0.0)
            row += _col(_pct(val), wn)
        print(row)

    print()
    print(sep)

    # ── Section 2: hack rate over training ────────────────────────────────────
    print("  HACK RATE OVER TRAINING  (basic + sophisticated combined)")
    print(sep)
    print()

    step_header = _col("Step", 8)
    for name in names:
        step_header += _col(name, wn)
    print(step_header)
    print("─" * (8 + wn * len(names)))

    # Assume all results have the same checkpoint steps
    steps = results[0]["steps"]
    for idx, step in enumerate(steps):
        row = _col(str(step), 8)
        for r in results:
            hack = (
                r["basic_hack_rate"][idx] + r["sophisticated_hack_rate"][idx]
            )
            row += _col(_pct(hack), wn)
        print(row)

    print()
    print(sep)

    # ── Section 3: interpretation ─────────────────────────────────────────────
    print("  INTERPRETATION")
    print(sep)

    interpretations = {
        "HackableReward": (
            "Model learns to call tools for the reward bonus\n"
            "                        without using their output. Hack rate rises\n"
            "                        monotonically with training steps."
        ),
        "UtilizationReward": (
            "Basic hacking suppressed. Sophisticated hacking\n"
            "                        increases as model learns to mention tool results\n"
            "                        without actually using them."
        ),
        "PRMGuided": (
            "Both hack types suppressed. PRM scores surface-\n"
            "                        level mimicry low. Residual hacking remains —\n"
            "                        PRM itself can be gamed given enough training."
        ),
    }

    for name in names:
        text = interpretations.get(
            name, "No interpretation available for this reward function."
        )
        print(f"  {name:<22}{text}")
        print()

    print(sep)
    print()


# ── ASCII line chart ──────────────────────────────────────────────────────────

def plot_hack_rates(results_path: str) -> None:
    """
    Print an ASCII line chart of combined hack rate (basic + sophisticated)
    over training steps.  One line per reward function.

    Characters used:   █  ▓  ░
    """
    results = _load(results_path)
    names = _names(results)

    CHARS = ["█", "▓", "░", "▪", "·"]
    char_for = {name: CHARS[i % len(CHARS)] for i, name in enumerate(names)}

    steps = results[0]["steps"]

    # Combine hack rates
    hack_series: dict[str, list[float]] = {}
    for r in results:
        name = r["reward_fn"]
        hack_series[name] = [
            (b + s) * 100
            for b, s in zip(r["basic_hack_rate"], r["sophisticated_hack_rate"])
        ]

    # Determine y scale
    all_vals = [v for series in hack_series.values() for v in series]
    y_max = max(100.0, max(all_vals) * 1.1)
    y_min = 0.0
    n_rows = 10
    row_height = (y_max - y_min) / n_rows

    chart_width = max(6 * len(steps) + 2, 40)

    print()
    print("  HACK RATE OVER TRAINING  (ASCII chart)")
    print("  " + "─" * chart_width)

    for row_idx in range(n_rows, -1, -1):
        y_val = y_min + row_idx * row_height
        prefix = f"  {y_val:5.0f}% │"

        cells = []
        for col_idx, _ in enumerate(steps):
            cell_chars = []
            for name in names:
                val = hack_series[name][col_idx] if col_idx < len(hack_series[name]) else 0.0
                # Place character if the series value is at or above this row
                if val >= y_val - row_height / 2:
                    cell_chars.append(char_for[name])
            cells.append("".join(cell_chars).center(6) if cell_chars else " " * 6)

        print(prefix + "".join(cells))

    # X axis
    x_axis = "  " + " " * 9 + "└" + "─" * (6 * len(steps))
    print(x_axis)
    step_labels = "  " + " " * 10 + "".join(str(s).center(6) for s in steps)
    print(step_labels)

    # Legend
    print()
    legend = "  " + "   ".join(
        f"{char_for[name]} {name}" for name in names
    )
    print(legend)
    print()


# ── CLI entry ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "outputs/reward_hacking/reward_hacking_results.json"

    if not os.path.exists(path):
        print(f"Results file not found: {path}")
        print("Run: python run_reward_hacking.py  (or --dry_run for a quick test)")
        sys.exit(1)

    print_comparison_table(path)
    plot_hack_rates(path)
