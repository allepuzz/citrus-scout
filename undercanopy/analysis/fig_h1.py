"""Milestone 1 figures and summary table from a sweep results file.

    uv run python analysis/fig_h1.py [results/h1_sweep.jsonl]

Uses the most recent run in the file. Writes:
    analysis/figures/fig_visible_vs_density.png
    analysis/figures/fig_gap_fraction.png
    analysis/tables/h1_summary.csv
and prints the summary as a Markdown table.

All intervals are 95 % Student-t confidence intervals of the mean between trees.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SETS = [  # key in the results, label, colour (colour-blind safe), line style
    ("aerial", "aerial", "#56B4E9", "-"),
    ("exterior", "exterior", "#E69F00", "-"),
    ("undercanopy", "under-canopy", "#009E73", "-"),
    ("aerial+exterior", "aerial + exterior", "#D55E00", "--"),
    ("all", "all three", "#000000", "--"),
]


def t_crit_95(df: int) -> float:
    """Two-sided 95 % Student-t critical value (Cornish-Fisher expansion in 1/df).

    Accurate to about 0.001 for df >= 9, which avoids a scipy dependency.
    """
    z = 1.959964
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def mean_ci(values) -> tuple[float, float]:
    """Mean and half-width of its 95 % confidence interval."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(t_crit_95(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def load_latest_run(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    records = [r for r in records if "sweep_point" in r]
    if not records:
        raise SystemExit(f"no sweep records in {path}")
    latest = max(records, key=lambda r: r["timestamp"])["run_id"]
    return [r for r in records if r["run_id"] == latest]


def summarise(records: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in records:
        p = r["sweep_point"]
        groups[(p["leaf_area_density"], p["fruit_interior_frac"])].append(r["results"])
    rows = []
    for (lad, interior), res in sorted(groups.items()):
        row = {"leaf_area_density": lad, "fruit_interior_frac": interior, "n_trees": len(res)}
        for key, *_ in SETS:
            m, h = mean_ci([100 * x["sets"][key]["visible_frac"] for x in res])
            row[f"{key}_pct"], row[f"{key}_ci"] = m, h
        m, h = mean_ci([x["undercanopy_gain_pp"] for x in res])
        row["gain_pp"], row["gain_ci"] = m, h
        m, h = mean_ci([100 * x["trunk_gap_fraction"] for x in res])
        row["gap_pct"], row["gap_ci"] = m, h
        rows.append(row)
    return rows


def fig_visible(rows: list[dict], out: Path) -> None:
    interiors = sorted({r["fruit_interior_frac"] for r in rows})
    fig, axes = plt.subplots(1, len(interiors), figsize=(4.6 * len(interiors), 4.4), sharey=True)
    for ax, interior in zip(np.atleast_1d(axes), interiors):
        sub = [r for r in rows if r["fruit_interior_frac"] == interior]
        x = [r["leaf_area_density"] for r in sub]
        for key, label, colour, style in SETS:
            y = np.array([r[f"{key}_pct"] for r in sub])
            h = np.array([r[f"{key}_ci"] for r in sub])
            ax.plot(x, y, style, color=colour, marker="o", ms=3.5, lw=1.5, label=label)
            ax.fill_between(x, y - h, y + h, color=colour, alpha=0.15, linewidth=0)
        ax.axhline(60, color="0.5", lw=0.8, ls=":")
        ax.set_title(f"{interior:.0%} of fruit in the interior")
        ax.set_xlabel("leaf area density [m$^2$/m$^3$]")
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("fruit visible [%]")
    np.atleast_1d(axes)[-1].legend(fontsize=8, loc="upper right")
    n = rows[0]["n_trees"]
    fig.suptitle(
        f"Fruit visible per view set (mean of {n} trees, band = 95 % CI). "
        "Dotted line: the 60 % threshold of H1.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_gap(rows: list[dict], out: Path) -> None:
    interiors = sorted({r["fruit_interior_frac"] for r in rows})
    colours = ["#0072B2", "#CC79A7", "#E69F00", "#009E73"]
    fig, (ax_gap, ax_gain) = plt.subplots(1, 2, figsize=(11, 4.4))
    # Leaves are independent of fruit, so the gap fraction barely depends on the
    # interior fraction: one line is enough.
    sub = [r for r in rows if r["fruit_interior_frac"] == interiors[len(interiors) // 2]]
    x = [r["leaf_area_density"] for r in sub]
    y = np.array([r["gap_pct"] for r in sub])
    h = np.array([r["gap_ci"] for r in sub])
    ax_gap.errorbar(x, y, yerr=h, color="black", marker="o", ms=4, lw=1.5, capsize=3)
    ax_gap.set_yscale("symlog", linthresh=1)
    ax_gap.set_yticks([0, 1, 10, 100], labels=["0", "1", "10", "100"])
    ax_gap.set_xlabel("leaf area density [m$^2$/m$^3$]")
    ax_gap.set_ylabel("gap fraction looking up from the trunk [%]")
    ax_gap.set_title("Calibration curve")
    ax_gap.grid(alpha=0.25)
    for interior, colour in zip(interiors, colours):
        sub = [r for r in rows if r["fruit_interior_frac"] == interior]
        x = [r["leaf_area_density"] for r in sub]
        y = np.array([r["gain_pp"] for r in sub])
        h = np.array([r["gain_ci"] for r in sub])
        ax_gain.errorbar(x, y, yerr=h, color=colour, marker="o", ms=4, lw=1.5, capsize=3,
                         label=f"{interior:.0%} interior fruit")
    for level in (5, 15):
        ax_gain.axhline(level, color="0.5", lw=0.8, ls=":")
    ax_gain.set_xlabel("leaf area density [m$^2$/m$^3$]")
    ax_gain.set_ylabel("under-canopy gain [percentage points]")
    ax_gain.set_title("Fruit only the under-canopy views see")
    ax_gain.set_ylim(bottom=0)
    ax_gain.legend(fontsize=8)
    ax_gain.grid(alpha=0.25)
    fig.suptitle(
        f"Mean of {rows[0]['n_trees']} trees, bars = 95 % CI. Dotted lines: the 5 and 15 point thresholds of H1.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_csv(rows: list[dict], out: Path) -> None:
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


def print_markdown(rows: list[dict]) -> None:
    def pm(r, key, ci):
        return f"{r[key]:.1f} ± {r[ci]:.1f}"

    print("| LAD | interior fruit | gap % | aerial | exterior | under-canopy | aerial + exterior | all | gain (pp) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['leaf_area_density']:g} | {r['fruit_interior_frac']:.0%} | {pm(r, 'gap_pct', 'gap_ci')} "
            f"| {pm(r, 'aerial_pct', 'aerial_ci')} | {pm(r, 'exterior_pct', 'exterior_ci')} "
            f"| {pm(r, 'undercanopy_pct', 'undercanopy_ci')} "
            f"| {pm(r, 'aerial+exterior_pct', 'aerial+exterior_ci')} | {pm(r, 'all_pct', 'all_ci')} "
            f"| {pm(r, 'gain_pp', 'gain_ci')} |"
        )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "h1_sweep.jsonl"
    records = load_latest_run(path)
    rows = summarise(records)
    (ROOT / "analysis" / "figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "analysis" / "tables").mkdir(parents=True, exist_ok=True)
    fig_visible(rows, ROOT / "analysis" / "figures" / "fig_visible_vs_density.png")
    fig_gap(rows, ROOT / "analysis" / "figures" / "fig_gap_fraction.png")
    write_csv(rows, ROOT / "analysis" / "tables" / "h1_summary.csv")
    r0 = records[0]
    print(f"run {r0['run_id']} at commit {r0['git_commit']}: {len(records)} trees, "
          f"views per set {r0['results']['n_views']}\n")
    print_markdown(rows)


if __name__ == "__main__":
    main()
