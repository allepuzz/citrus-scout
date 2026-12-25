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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from undercanopy.camera import undercanopy_views
from undercanopy.run import _git_commit

from .control import DriveParams, SteerDriveParams, GaitParams, NavParams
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
    raise ValueError(f"unknown robot: {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", default="results/locomotion.jsonl")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    points = photo_points(cfg.get("points", {"crown_radius": 1.8}))
    task, nav = TaskParams(**cfg.get("task", {})), NavParams(**cfg.get("nav", {}))
    planner = PlannerParams(**cfg.get("planner", {}))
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
    with out.open("a", encoding="utf-8") as fh:
        for terrain_cfg in cfg["terrains"]:
            params = TerrainParams(**terrain_cfg)
            # Flat ground has nothing to randomise: one run is enough.
            for seed in (list(seeds)[:1] if params.kind == "flat" else seeds):
                terrain = sample_terrain(params, seed)
                for name, robot_cfg in cfg["robots"].items():
                    robot, controller = make_robot(name, robot_cfg)
                    results = simulate(robot, controller, terrain, points, task, nav, planner=planner)
                    record = {**header, "seed": seed, "robot": name, "robot_params": robot.describe(),
                              "controller": controller.describe(), "terrain": terrain.describe(),
                              "task": task.describe(), "nav": nav.describe(),
                              "planner": planner.describe(), "results": results}
                    fh.write(json.dumps(record) + "\n")
                    n += 1
            fh.flush()
            print(f"{terrain_cfg} done, {time.time() - start:.0f} s elapsed")
    print(f"run {header['run_id']}: appended {n} lines to {out}")


if __name__ == "__main__":
    main()
