"""Check the value an exploring robot gives each photograph against what the photograph brought.

For every run, one line is appended to the output file with, per photograph,
the value worked out beforehand from the robot's map (``Explorer.value``) and
the leaf undersides, hidden from outside the crown, that the photograph was
the first to see (``photos.leaves_added``). The first photograph of a run is
taken where the robot starts, before it has a map, and is left out of the
summary printed at the end.

    uv run python -m locomotion.photo_value configs/locomotion_orchard.yaml \
        --robots rover steer_rover --seeds 3 4 5 --out results/photo_value.jsonl
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .explore import Explorer, ExploreParams
from .photos import leaves_added
from .render import setup
from .run import load_config
from .sim import simulate

BINS = (0.0, 0.1, 0.2, 0.3, 0.5, 1.01)


def run(cfg: dict, robot_name: str, seed: int, leaf_density: float, min_value: float,
        choose: str = "nearest") -> dict:
    robot, controller, terrain, _, task, nav, planner, _, (tree, _) = setup(
        cfg, robot_name, 0, seed, leaf_density)
    explorer = Explorer(tree, ExploreParams(min_value=min_value, choose=choose))
    result = simulate(robot, controller, terrain, np.zeros((0, 2)), task, nav, planner=planner,
                      explorer=explorer)
    done = [s for s in result["stops"] if s["reached"]]
    added = leaves_added(tree, np.array([s["xy"] for s in done]).reshape(-1, 2), robot.camera_height)
    return {"robot": robot_name, "choose": choose, "seed": seed, "leaf_density": leaf_density,
            "photos": len(done), "goals": len(result["stops"]),
            "route_time_s": result["route_time_s"], "valid": result["validity"]["valid"], "tipped_over": result["tipped_over"],
            "exploration": result["exploration"], "n_leaves": int(len(tree.leaf_centres)),
            "value": [s["value"] for s in done], "leaves_added": added.tolist()}


def _job(job: tuple) -> dict:
    return run(*job)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--robots", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--leaf-density", type=float, default=4.0)
    parser.add_argument("--min-value", type=float, default=0.0)
    parser.add_argument("--choose", choices=("nearest", "value"), default="nearest")
    parser.add_argument("--out", default="results/photo_value.jsonl")
    parser.add_argument("--jobs", type=int, default=1, help="runs at the same time")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    values, leaves = [], []
    jobs = [(cfg, name, seed, args.leaf_density, args.min_value, args.choose)
            for name in args.robots for seed in args.seeds]
    with ProcessPoolExecutor(args.jobs) as pool:
        for row in pool.map(_job, jobs):  # in the order given, whatever the number of jobs
            name, seed = row["robot"], row["seed"]
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            v, a = np.array(row["value"][1:]), np.array(row["leaves_added"][1:])
            values += v.tolist()
            leaves += a.tolist()
            r = np.corrcoef(v, a)[0, 1] if len(v) > 2 else float("nan")
            total = np.cumsum(row["leaves_added"])
            after = ", ".join(f"{total[min(n, len(total)) - 1]} after {n}" for n in (10, 20))
            print(f"{name} seed {seed}, {args.choose}: {row['photos']} photos, "
                  f"{row['route_time_s']:.0f} s, {total[-1]} leaf undersides added ({after}), "
                  f"{row['exploration']['edges_left']} edges left, correlation {r:.2f}", flush=True)
    values, leaves = np.array(values), np.array(leaves)
    print(f"all runs: {len(values)} photographs, correlation {np.corrcoef(values, leaves)[0, 1]:.2f}")
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (values >= lo) & (values < hi)
        if m.any():
            print(f"  value {lo:.1f} to {min(hi, 1.0):.1f}: {m.sum()} photographs, "
                  f"{leaves[m].mean():.0f} leaf undersides added each on average")


if __name__ == "__main__":
    main()
