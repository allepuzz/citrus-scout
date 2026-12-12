"""Leaf study figure and summary table from a leaf sweep results file.

    uv run python analysis/fig_leaves.py [results/leaf_sweep.jsonl]

Uses the most recent run in the file. Writes:
    analysis/figures/fig_leaf_coverage.png
    analysis/tables/leaf_summary.csv
and prints the summary at 0.5 px/mm as a Markdown table.

All intervals are 95 % Student-t confidence intervals of the mean between trees.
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
from fig_h1 import ROOT, SETS, load_latest_run, mean_ci  # noqa: E402

SIDES = [("upper", "upper side"), ("lower", "underside")]
KEYS = ["upper", "lower", "upper_interior", "lower_interior", "either"]


def summarise(records: list[dict]) -> list[dict]:
    """One row per (density, view set, threshold) with mean and CI of each share, in %."""
    groups = defaultdict(list)
    for r in records:
        groups[r["sweep_point"]["leaf_area_density"]].append(r["results"])
    rows = []
    for lad in sorted(groups):
        res = groups[lad]
        gap, _ = mean_ci([100 * x["trunk_gap_fraction"] for x in res])
        for name in res[0]["leaves"]["sets"]:
            for thr in res[0]["leaves"]["sets"][name]:
                row = {"leaf_area_density": lad, "gap_pct": gap, "view_set": name,
                       "min_px_per_mm": float(thr), "n_trees": len(res)}
                for key in KEYS:
                    m, h = mean_ci([100 * x["leaves"]["sets"][name][thr][key] for x in res])
                    row[f"{key}_pct"], row[f"{key}_ci"] = m, h
                rows.append(row)
    return rows


def figure(rows: list[dict], path: Path) -> None:
    thresholds = sorted({r["min_px_per_mm"] for r in rows})
    fig, axes = plt.subplots(len(SIDES), len(thresholds), figsize=(4 * len(thresholds), 6.4),
                             sharex=True, sharey=True, squeeze=False)
    for i, (side, side_label) in enumerate(SIDES):
        for j, thr in enumerate(thresholds):
            ax = axes[i][j]
            for key, label, colour, style in SETS:
                sel = [r for r in rows if r["view_set"] == key and r["min_px_per_mm"] == thr]
                ax.errorbar([r["leaf_area_density"] for r in sel], [r[f"{side}_pct"] for r in sel],
                            yerr=[r[f"{side}_ci"] for r in sel], label=label, color=colour,
                            linestyle=style, marker="o", markersize=3, capsize=2)
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"at least {thr:g} px/mm")
            if i == len(SIDES) - 1:
                ax.set_xlabel("leaf area density [m$^2$/m$^3$]")
            if j == 0:
                ax.set_ylabel(f"leaves with {side_label} seen [%]")
    axes[0][-1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Leaf sides seen by each view set (mean of 30 trees, 95 % CI)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "leaf_sweep.jsonl"
    records = load_latest_run(src)
    rows = summarise(records)
    table = ROOT / "analysis" / "tables" / "leaf_summary.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure(rows, ROOT / "analysis" / "figures" / "fig_leaf_coverage.png")

    print(f"run {records[0]['run_id']} at commit {records[0]['git_commit']}, {len(records)} trees")
    for thr in sorted({r["min_px_per_mm"] for r in rows}):
        print(f"\nThreshold {thr:g} px/mm. Upper side % / underside %\n")
        names = [k for k, *_ in SETS]
        print("| LAD | gap % | " + " | ".join(names) + " |")
        print("|---|---|" + "---|" * len(names))
        for lad in sorted({r["leaf_area_density"] for r in rows}):
            sel = {r["view_set"]: r for r in rows
                   if r["leaf_area_density"] == lad and r["min_px_per_mm"] == thr}
            cells = [f"{sel[n]['upper_pct']:.1f} / {sel[n]['lower_pct']:.1f}" for n in names]
            print(f"| {lad:g} | {sel[names[0]]['gap_pct']:.1f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
