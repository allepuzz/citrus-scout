"""Leaves seen by each robot's own photographs: table and figure.

    uv run python analysis/fig_leaves_seen.py [results/leaves_seen_orchard.jsonl ...]

Uses the most recent run in each file and keeps the files apart. Writes
    analysis/figures/fig_leaves_seen.png
    analysis/tables/leaves_seen_summary.csv
(``leaves_seen_still`` when every file given ends in ``_still``)
and prints the table at 0.5 px/mm. Values are percentages of all leaf
undersides: ``lower`` is what the photographs see, ``hidden`` the part of it
that the aerial and exterior views do not see. Means over grounds with 95 %
Student-t intervals; ``minus_grid`` is the difference from the 20 level
photographs of the leaf study, paired by ground.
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
from fig_h1 import ROOT, mean_ci  # noqa: E402
from fig_locomotion import COLOURS, DRAWN, load_latest_run  # noqa: E402

ROBOTS = ("steer_rover", "rover", "hexapod_touch", "hexapod")
SHOWN = "0.5"  # px/mm, the threshold of the printed table and the figure
ALPHA = {"grid": 0.25, "reached": 0.5, "posed": 0.75, "blurred_33ms": 1.0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    files = [Path(a) for a in sys.argv[1:]] or [ROOT / "results" / f"leaves_seen_orchard{part}.jsonl"
                                                for part in ("", "_heldout")]
    rows, panels = [], []
    for src in files:
        records = load_latest_run(src)
        seeds = sorted({r["seed"] for r in records})
        grounds = f"grounds {seeds[0]} to {seeds[-1]}"
        if records[0]["run"].get("shutter_wait_s_mean") is not None:
            for robot in ROBOTS:
                runs = [r["run"] for r in records if r["robot"] == robot]
                waits = [x["shutter_wait_s_mean"] for x in runs if x["shutter_wait_s_mean"] is not None]
                print(f"{grounds}, {robot}: wait before the shutter {mean_ci(waits)[0]:.2f} s, "
                      f"route {mean_ci([x['route_time_s'] for x in runs])[0]:.0f} s, "
                      f"{sum(x['n_not_still'] for x in runs)} of {sum(x['n_reached'] for x in runs)} "
                      "photographs taken at the time limit")
        cells = defaultdict(dict)  # (density, robot, set, threshold, what) -> {seed: percent}
        for r in records:
            for density, d in r["leaves"].items():
                for name, by_t in d["sets"].items():
                    for t, v in by_t.items():
                        for what in ("lower", "hidden"):
                            cells[(density, r["robot"], name, t, what)][r["seed"]] = 100 * v[what]
        for (density, robot, name, t, what), by_seed in cells.items():
            grid = cells[(density, robot, "grid", t, what)]
            mean, ci = mean_ci([by_seed[s] for s in seeds])
            diff, diff_ci = mean_ci([by_seed[s] - grid[s] for s in seeds])
            rows.append({"grounds": grounds, "run_id": records[0]["run_id"], "leaf_density": density,
                         "robot": robot, "photographs": name, "px_per_mm": t, "what": what,
                         "n_grounds": len(seeds), "pct": round(mean, 2), "pct_ci": round(ci, 2),
                         "minus_grid": round(diff, 2), "minus_grid_ci": round(diff_ci, 2)})
        outside = defaultdict(dict)
        for r in records:
            for density, d in r["leaves"].items():
                outside[density][r["seed"]] = 100 * d["outside"][SHOWN]
        panels += [(grounds, density, outside[density]) for density in sorted(outside, key=float)]

    still = "_still" if all(f.stem.endswith("_still") for f in files) else ""
    out = ROOT / "analysis" / "tables" / f"leaves_seen{still}_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    index = {(r["grounds"], r["leaf_density"], r["robot"], r["photographs"], r["px_per_mm"], r["what"]): r
             for r in rows}
    sets = [s for s in ALPHA if any(r["photographs"] == s for r in rows)]
    for grounds, density, seen_outside in panels:
        mean, ci = mean_ci(list(seen_outside.values()))
        print(f"\n{grounds}, leaf density {density}, {SHOWN} px/mm. "
              f"Undersides seen from outside: {mean:.1f} ± {ci:.1f} %")
        print("| Hidden undersides found, % of all | " + " | ".join(f"`{r}`" for r in ROBOTS) + " |")
        print("|---|" + "---|" * len(ROBOTS))
        for name in sets:
            cell = [index[(grounds, density, robot, name, SHOWN, "hidden")] for robot in ROBOTS]
            print(f"| {name} | " + " | ".join(f"{c['pct']:.1f} ± {c['pct_ci']:.1f}" for c in cell) + " |")
        cell = [index[(grounds, density, robot, "posed", SHOWN, "hidden")] for robot in ROBOTS]
        print("| posed minus grid | "
              + " | ".join(f"{c['minus_grid']:.1f} ± {c['minus_grid_ci']:.1f}" for c in cell) + " |")

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), sharey=True, squeeze=False)
    width = 0.8 / len(sets)
    for ax, (grounds, density, _) in zip(axes[0], panels):
        for i, robot in enumerate(DRAWN):
            for k, name in enumerate(sets):
                c = index[(grounds, density, robot, name, SHOWN, "hidden")]
                ax.bar(i + (k - (len(sets) - 1) / 2) * width, c["pct"], width, yerr=c["pct_ci"],
                       color=COLOURS[robot], alpha=ALPHA[name], capsize=2,
                       label=name if i == 0 else None)
        ax.set_xticks(range(len(DRAWN)), DRAWN, rotation=20, ha="right")
        ax.set_title(f"{grounds}, leaf density {density}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel(f"hidden undersides found at {SHOWN} px/mm\n[% of all leaves]")
    axes[0][-1].legend(title="photographs", fontsize=8, title_fontsize=8, loc="upper right")
    fig.tight_layout()
    target = ROOT / "analysis" / "figures" / f"fig_{out.stem.removesuffix('_summary')}.png"
    fig.savefig(target, dpi=160)
    print(f"\nwrote {out.relative_to(ROOT)} and {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
