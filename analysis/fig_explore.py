"""The exploring robot on many grounds: table and figure.

    uv run python analysis/fig_explore.py [results/photo_choice_heldout.jsonl]

Writes, named after the results file:
    analysis/figures/fig_<name>.png
    analysis/tables/<name>_summary.csv
and prints the table. Leaf undersides added are those hidden from outside the
crown that the robot's photographs were the first to see, as a percentage of
all leaves. A run with fewer than 10 or 20 photographs counts what it had at
its end. Means over grounds with 95 % Student-t intervals; ``value minus
nearest`` is paired by ground.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_h1 import ROOT, mean_ci  # noqa: E402
from fig_locomotion import COLOURS, DRAWN  # noqa: E402

ROBOTS = ("steer_rover", "rover", "hexapod_touch", "hexapod")
RULES = ("nearest", "value")
COLUMNS = [("added10_pct", "Undersides added, 10 photos %", ".1f"), ("added20_pct", "20 photos %", ".1f"),
           ("photos", "Photos", ".0f"), ("dropped", "Goals dropped", ".1f"), ("route_time_s", "Route time s", ".0f")]


def measures(r: dict) -> dict:
    total = np.cumsum(r["leaves_added"]) if r["leaves_added"] else np.zeros(1)
    after = lambda n: 100 * float(total[min(n, len(total)) - 1]) / r["n_leaves"]  # noqa: E731
    return {"added10_pct": after(10), "added20_pct": after(20), "photos": r["photos"],
            "dropped": r["exploration"]["edges_given_up"], "route_time_s": r["route_time_s"]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "photo_choice_heldout.jsonl"
    with src.open(encoding="utf-8") as fh:
        runs = {(r["robot"], r["choose"], r["seed"]): r for r in map(json.loads, fh)}  # the last one wins
    seeds = sorted({k[2] for k in runs})
    rows = []
    for robot in ROBOTS:
        by_rule = {rule: [measures(runs[(robot, rule, s)]) for s in seeds] for rule in RULES}
        for rule in RULES:
            row = {"robot": robot, "rule": rule, "n_grounds": len(seeds),
                   "invalid": sum(not runs[(robot, rule, s)]["valid"] for s in seeds),
                   "tipped_over": sum(runs[(robot, rule, s)]["tipped_over"] for s in seeds)}
            for col, _, _ in COLUMNS:
                row[col], row[f"{col}_ci"] = mean_ci([m[col] for m in by_rule[rule]])
            rows.append(row)
        row = {"robot": robot, "rule": "value minus nearest", "n_grounds": len(seeds)}
        for col, _, _ in COLUMNS:
            row[col], row[f"{col}_ci"] = mean_ci([v[col] - n[col] for v, n in zip(by_rule["value"], by_rule["nearest"])])
        rows.append(row)

    table = ROOT / "analysis" / "tables" / f"{src.stem}_summary.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), restval="")
        writer.writeheader()
        writer.writerows(rows)

    values = np.concatenate([r["value"][1:] for r in runs.values()])
    added = np.concatenate([r["leaves_added"][1:] for r in runs.values()])
    print(f"grounds {seeds[0]} to {seeds[-1]}, {len(runs)} runs, {len(values)} photographs; "
          f"correlation of a photograph's value with the undersides it adds: {np.corrcoef(values, added)[0, 1]:.2f}\n")
    print("| Robot | Rule | " + " | ".join(label for _, label, _ in COLUMNS) + " |")
    print("|---|---|" + "---|" * len(COLUMNS))
    for r in rows:
        print(f"| {r['robot']} | {r['rule']} | "
              + " | ".join(f"{r[c]:{fmt}} ± {r[c + '_ci']:{fmt}}" for c, _, fmt in COLUMNS) + " |")
    print("\nruns failing the validity check:", sum(r.get("invalid", 0) for r in rows),
          "; tipped over:", sum(r.get("tipped_over", 0) for r in rows))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (col, label, _) in zip(axes, [COLUMNS[1], COLUMNS[3], COLUMNS[4]]):
        for i, robot in enumerate(DRAWN):
            for k, rule in enumerate(RULES):
                r = next(x for x in rows if x["robot"] == robot and x["rule"] == rule)
                ax.bar(i + (k - 0.5) * 0.38, r[col], 0.36, yerr=r[f"{col}_ci"], capsize=2,
                       color=COLOURS[robot], alpha=0.45 if rule == "nearest" else 1.0,
                       label=rule if i == 0 else None)
        ax.set_xticks(range(len(DRAWN)), DRAWN, rotation=20, ha="right", fontsize=8)
        ax.set_title("undersides added in 20 photos [% of leaves]" if col == "added20_pct" else label.lower(),
                     fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(title="rule", fontsize=8, title_fontsize=8)
    fig.suptitle(f"Exploring robot, grounds {seeds[0]} to {seeds[-1]} (mean, 95 % CI)")
    fig.tight_layout()
    fig.savefig(ROOT / "analysis" / "figures" / f"fig_{src.stem}.png", dpi=150)


if __name__ == "__main__":
    main()
