"""Robot comparison table and figure from a locomotion results file.

    uv run python analysis/fig_locomotion.py [results/locomotion.jsonl]

Uses the most recent run in the file. Writes, named after the results file:
    analysis/figures/fig_<name>.png
    analysis/tables/<name>_summary.csv
and prints the table. Values are means over seeds with 95 % Student-t
intervals; flat ground is a single run and has no interval. Shutter metrics
average over the points each robot reached, so they are not paired when the
two robots reached different points.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_h1 import ROOT, mean_ci  # noqa: E402

METRICS = [  # key in results, column, axis label, scale
    ("reached_frac", "reached_pct", "photo points reached [%]", 100.0),
    ("route_time_s", "route_time_s", "route time [s]", 1.0),
    ("shutter_peak_omega_deg_s_mean", "shutter_omega_deg_s", "camera rotation at shutter [deg/s]", 1.0),
    ("shutter_tilt_deg_mean", "shutter_tilt_deg", "camera tilt at shutter [deg]", 1.0),
    ("energy_per_m_J", "energy_per_m_J", "energy per metre [J/m]", 1.0),
    ("moving_rms_omega_deg_s", "moving_omega_deg_s", "camera rotation while moving, RMS [deg/s]", 1.0),
]
COLOURS = {"rover": "#D55E00", "steer_rover": "#E69F00", "hexapod": "#0072B2",
           "hexapod_touch": "#56B4E9"}
DRAWN = ("steer_rover", "rover", "hexapod_touch")  # the figures; the tables keep every robot


def load_latest_run(path: Path) -> list[dict]:
    """Records of the last run id that appears in the file."""
    with path.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    if not records:
        raise SystemExit(f"no records in {path}")
    return [r for r in records if r["run_id"] == records[-1]["run_id"]]


def terrain_label(t: dict) -> str:
    if t["kind"] == "ridged":
        return f"ridges {100 * t['ridge_height']:g} cm"
    return t["kind"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "locomotion.jsonl"
    records = load_latest_run(src)
    groups, order = defaultdict(list), []
    for r in records:
        key = (terrain_label(r["terrain"]), r["robot"])
        groups[key].append(r["results"])
        if key[0] not in order:
            order.append(key[0])
    robots = sorted({k[1] for k in groups}, reverse=True)

    rows = []
    for terrain in order:
        for robot in robots:
            res = groups[(terrain, robot)]
            row = {"terrain": terrain, "robot": robot, "n_runs": len(res),
                   "tipped_over": sum(x["tipped_over"] for x in res)}
            # Points the planner found no path to, and success among the rest.
            blocked = [100 * x.get("n_blocked", 0) / x["n_points"] for x in res]
            row["blocked_pct"], row["blocked_pct_ci"] = mean_ci(blocked)
            open_pts = [100 * x["n_reached"] / max(1, x["n_points"] - x.get("n_blocked", 0)) for x in res]
            row["reached_of_unblocked_pct"], row["reached_of_unblocked_pct_ci"] = mean_ci(open_pts)
            for key, col, _, scale in METRICS:
                vals = [scale * x[key] for x in res if x[key] is not None]
                m, h = mean_ci(vals) if vals else (float("nan"), float("nan"))
                row[col], row[f"{col}_ci"] = m, h
            rows.append(row)
    table = ROOT / "analysis" / "tables" / f"{src.stem}_summary.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    x = np.arange(len(order))
    robots = [r for r in DRAWN if r in robots]
    for ax, (_, col, label, _) in zip(axes.ravel(), METRICS):
        for j, robot in enumerate(robots):
            sel = [next(r for r in rows if r["terrain"] == t and r["robot"] == robot) for t in order]
            err = [0 if np.isnan(r[f"{col}_ci"]) else r[f"{col}_ci"] for r in sel]
            step = 0.76 / len(robots)
            ax.bar(x + (j - (len(robots) - 1) / 2) * step, [r[col] for r in sel], 0.95 * step, yerr=err, capsize=2,
                   label=robot, color=COLOURS.get(robot))
        ax.set_xticks(x, order, rotation=20, ha="right", fontsize=8)
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[1][0].legend(loc="upper left", fontsize=8)  # the one panel with room for it
    fig.suptitle("Robots on the photo route (mean over seeds, 95 % CI)")
    fig.tight_layout()
    fig.savefig(ROOT / "analysis" / "figures" / f"fig_{src.stem}.png", dpi=150)

    def cell(r, col, fmt):
        ci = "" if np.isnan(r[f"{col}_ci"]) else f" ± {r[f'{col}_ci']:{fmt}}"
        return f"{r[col]:{fmt}}{ci}"

    print(f"run {records[0]['run_id']} at commit {records[0]['git_commit']}, {len(records)} runs\n")
    print("| Terrain | Robot | Runs | Reached % | Route time s | Shutter deg/s | Tilt deg | J/m | Moving deg/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['terrain']} | {r['robot']} | {r['n_runs']} | {cell(r, 'reached_pct', '.0f')} | "
              f"{cell(r, 'route_time_s', '.0f')} | {cell(r, 'shutter_omega_deg_s', '.2f')} | "
              f"{cell(r, 'shutter_tilt_deg', '.1f')} | {cell(r, 'energy_per_m_J', '.0f')} | "
              f"{cell(r, 'moving_omega_deg_s', '.0f')} |")


if __name__ == "__main__":
    main()
