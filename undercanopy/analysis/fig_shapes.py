"""Compare crown shapes in the leaf study.

    uv run python analysis/fig_shapes.py

Reads the latest run of results/leaf_sweep.jsonl (ellipsoid) and of
results/leaf_shape_sweep.jsonl (domes). Writes:
    analysis/figures/fig_leaf_shapes.png
    analysis/tables/leaf_shapes.csv
and prints the table. Shares are leaves with the underside (or upper side) seen
at 0.5 px/mm or better; intervals are 95 % Student-t between trees.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_h1 import ROOT, load_latest_run, mean_ci  # noqa: E402

THRESHOLD = "0.5"
SHAPES = [("ellipsoid", "full ellipsoid", "#0072B2"), ("dome k=0.5", "dome, half ellipsoid", "#D55E00"),
          ("dome k=1", "dome, paraboloid", "#009E73")]


def shape_of(record: dict) -> str:
    tree = record["tree"]
    if tree.get("crown_shape", "ellipsoid") == "ellipsoid":
        return "ellipsoid"
    return f"dome k={tree['crown_exponent']:g}"


def summarise(records: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in records:
        groups[(shape_of(r), r["tree"]["leaf_area_density"])].append(r["results"])
    rows = []
    for (shape, lad), res in sorted(groups.items()):
        row = {"crown": shape, "leaf_area_density": lad, "n_trees": len(res)}
        row["gap_pct"], _ = mean_ci([100 * x["trunk_gap_fraction"] for x in res])
        for side in ("upper", "lower"):
            get = lambda x, name: 100 * x["leaves"]["sets"][name][THRESHOLD][side]  # noqa: E731
            row[f"{side}_outside_pct"], row[f"{side}_outside_ci"] = mean_ci(
                [get(x, "aerial+exterior") for x in res])
            row[f"{side}_all_pct"], row[f"{side}_all_ci"] = mean_ci([get(x, "all") for x in res])
            row[f"{side}_gain_pp"], row[f"{side}_gain_ci"] = mean_ci(
                [get(x, "all") - get(x, "aerial+exterior") for x in res])
        rows.append(row)
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    records = (load_latest_run(ROOT / "results" / "leaf_sweep.jsonl")
               + load_latest_run(ROOT / "results" / "leaf_shape_sweep.jsonl"))
    rows = summarise(records)
    table = ROOT / "analysis" / "tables" / "leaf_shapes.csv"
    with table.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharex=True)
    for key, label, colour in SHAPES:
        sel = [r for r in rows if r["crown"] == key]
        x = [r["leaf_area_density"] for r in sel]
        axes[0].errorbar(x, [r["lower_outside_pct"] for r in sel], color=colour, linestyle="--",
                         marker="o", markersize=3)
        axes[0].errorbar(x, [r["lower_all_pct"] for r in sel], color=colour, linestyle="-",
                         marker="o", markersize=3, label=label)
        axes[1].errorbar(x, [r["lower_gain_pp"] for r in sel], yerr=[r["lower_gain_ci"] for r in sel],
                         color=colour, marker="o", markersize=3, capsize=2, label=label)
    axes[0].set_ylabel("leaves with underside seen [%]")
    axes[0].set_title("dashed: aerial + exterior; solid: plus under-canopy")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("gain from under-canopy views [points]")
    axes[1].set_title("gain in undersides seen")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("leaf area density [m$^2$/m$^3$]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Crown shape, undersides at {THRESHOLD} px/mm or better (30 trees per point)")
    fig.tight_layout()
    fig.savefig(ROOT / "analysis" / "figures" / "fig_leaf_shapes.png", dpi=150)

    print("| Crown | LAD | gap % | underside outside | underside all | gain pp | upper gain pp |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['crown']} | {r['leaf_area_density']:g} | {r['gap_pct']:.1f} | "
              f"{r['lower_outside_pct']:.1f} | {r['lower_all_pct']:.1f} | "
              f"{r['lower_gain_pp']:.1f} ± {r['lower_gain_ci']:.1f} | "
              f"{r['upper_gain_pp']:.1f} ± {r['upper_gain_ci']:.1f} |")


if __name__ == "__main__":
    main()
