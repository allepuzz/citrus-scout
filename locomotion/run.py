"""CLI: YAML config -> one line per (robot, terrain, seed) appended to a .jsonl.

    uv run --group locomotion python -m locomotion.run configs/locomotion.yaml

Each line holds the resolved parameters, the seed, the git commit, a run id
shared by all lines of one invocation, and the metrics.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from undercanopy.camera import undercanopy_views
from undercanopy.run import _git_commit

from .control import DriveParams, SteerDriveParams, GaitParams, NavParams, TouchGaitParams
from .planner import PlannerParams
from .models import HexapodParams, RoverParams, SteerRoverParams, TerrainParams, sample_terrain
from .sim import TaskParams, simulate

KEYS = {"seeds", "points", "task", "nav", "planner", "robots", "terrains"}


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    unknown = set(cfg) - KEYS
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return cfg


def photo_points(points_cfg: dict) -> np.ndarray:
    """Ground positions of the under-canopy views, the same grid as the leaf study."""
    return np.array([cam.position[:2] for cam in undercanopy_views(**points_cfg)])


def make_robot(name: str, cfg: dict):
    """(robot params, controller params) from a ``robots`` entry."""
    cfg = cfg or {}
    if name == "rover":
        return RoverParams(**cfg.get("params", {})), DriveParams(**cfg.get("drive", {}))
    if name == "steer_rover":
        return SteerRoverParams(**cfg.get("params", {})), SteerDriveParams(**cfg.get("drive", {}))
    if name == "hexapod":
        return HexapodParams(**cfg.get("params", {})), GaitParams(**cfg.get("gait", {}))
    if name == "hexapod_touch":  # the same machine with a controller that feels the ground
        return HexapodParams(**cfg.get("params", {})), TouchGaitParams(**cfg.get("gait", {}))
    raise ValueError(f"unknown robot: {name}")


def _one(job: tuple) -> dict:
    """One (terrain, seed, robot) run, as the part of its line that the run header lacks."""
    cfg, terrain_cfg, seed, name = job
    points = photo_points(cfg.get("points", {"crown_radius": 1.8}))
    task, nav = TaskParams(**cfg.get("task", {})), NavParams(**cfg.get("nav", {}))
    planner = PlannerParams(**cfg.get("planner", {}))
    terrain = sample_terrain(TerrainParams(**terrain_cfg), seed)
    robot, controller = make_robot(name, cfg["robots"][name])
    results = simulate(robot, controller, terrain, points, task, nav, planner=planner)
    return {"seed": seed, "robot": name, "robot_params": robot.describe(),
            "controller": controller.describe(), "terrain": terrain.describe(),
            "task": task.describe(), "nav": nav.describe(), "planner": planner.describe(),
            "results": results}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", default="results/locomotion.jsonl")
    parser.add_argument("--jobs", type=int, default=1, help="runs at the same time")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seeds = range(cfg["seeds"]["start"], cfg["seeds"]["start"] + cfg["seeds"]["count"])
    header = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "config_file": Path(args.config).as_posix(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    start, n = time.time(), 0
    jobs = []
    for terrain_cfg in cfg["terrains"]:
        # Flat ground has nothing to randomise: one run is enough.
        flat = TerrainParams(**terrain_cfg).kind == "flat"
        for seed in (list(seeds)[:1] if flat else seeds):
            jobs += [(cfg, terrain_cfg, seed, name) for name in cfg["robots"]]
    # Runs do not depend on one another, so the lines are the same for any number of jobs.
    with out.open("a", encoding="utf-8") as fh, ProcessPoolExecutor(args.jobs) as pool:
        for record in pool.map(_one, jobs):
            fh.write(json.dumps({**header, **record}) + "\n")
            fh.flush()
            n += 1
            print(f"{n}/{len(jobs)} runs, {time.time() - start:.0f} s elapsed", flush=True)
    print(f"run {header['run_id']}: appended {n} lines to {out}")


if __name__ == "__main__":
    main()
