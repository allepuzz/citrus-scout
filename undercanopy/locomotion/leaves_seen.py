"""What each robot's own photographs see of the leaves.

    uv run --group locomotion python -m locomotion.leaves_seen configs/leaves_seen.yaml \\
        configs/locomotion_orchard.yaml --out results/leaves_seen_orchard.jsonl --jobs 8

Every run of the locomotion config is simulated again to get the camera at each
photograph, and the photographs are cast on a tree whose seed is the ground's.
The tree stands on the ground at its trunk, so a raised bed lifts it too.
One line per (seed, robot). For each leaf density and each set of photographs
it holds the share of leaf undersides seen at each threshold (``lower``) and the
part of that share hidden from the aerial and exterior views (``hidden``).

Sets of photographs (HYPOTHESES.md, addendum of 2026-12-21):

* ``grid``: one level photograph exactly at each photo point;
* ``reached``: the same, only at the points the robot reached;
* ``posed``: the robot's real camera at each stop;
* ``blurred_<ms>``: ``posed``, less sharp by the blur of that exposure.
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

from undercanopy.camera import Camera, aerial_views, exterior_views, undercanopy_views
from undercanopy.leaves import LOWER, LeafParams, observe_leaves
from undercanopy.run import _git_commit
from undercanopy.tree import TreeParams, generate_tree
from undercanopy.visibility import Scene

from .control import NavParams
from .models import TerrainParams, sample_terrain
from .planner import PlannerParams
from .run import load_config, make_robot, photo_points
from .sim import TaskParams, simulate

KEYS = {"tree", "leaf_area_density", "camera", "views", "leaves", "exposure_s"}
SUMMARY = ("n_points", "n_reached", "n_blocked", "tipped_over", "route_time_s",
           "shutter_tilt_deg_mean", "shutter_peak_omega_deg_s_mean", "shutter_wait_s_mean",
           "n_not_still")


def stop_camera(stop: dict, intrinsics: dict, ground: float = 0.0) -> Camera:
    """The robot's camera as it was at a photograph, seen from a tree standing at height ``ground``."""
    position = np.array(stop["camera_pos"]) - [0.0, 0.0, ground]
    return Camera(position, np.array(stop["camera_rot"]), **intrinsics)


def blur_px(camera: Camera, points: np.ndarray, omega: float, speed: float, exposure: float) -> np.ndarray:
    """Upper bound of the smear of each point on the image during the exposure, in pixels.

    ``omega`` is the camera's angular speed in rad/s and ``speed`` its linear
    speed in m/s. Points behind the camera get an infinite blur.
    """
    _, depth = camera.project(points)
    with np.errstate(divide="ignore"):
        rate = omega + np.where(depth > 0, speed / np.maximum(depth, 1e-9), np.inf)
    return rate * exposure * camera.focal_px


def undersides(scene: Scene, camera: Camera, params: LeafParams, floor: float,
               motion: tuple[float, float, float] | None = None) -> np.ndarray:
    """Resolution of each leaf underside for one camera; ``motion`` is (omega, speed, exposure)."""
    res = observe_leaves(scene, camera, params, floor)[LOWER]
    if motion is not None:
        res = res / np.maximum(1.0, blur_px(camera, scene.tree.leaf_centres, *motion))
    return res


def best(resolutions, n: int) -> np.ndarray:
    out = np.zeros(n)
    for r in resolutions:
        np.maximum(out, r, out=out)
    return out


def leaves_seen(tree, stops: list[dict], grid: list[Camera], cfg: dict, outside: np.ndarray,
                ground: float = 0.0) -> dict:
    """Shares of leaf undersides seen by each set of photographs, per threshold.

    ``ground`` is the height of the ground at the trunk, where the tree stands.
    """
    scene, n = Scene(tree), len(tree.leaf_centres)
    intrinsics = cfg["camera"]
    leaf_cfg = dict(cfg["leaves"])
    thresholds = [float(t) for t in leaf_cfg.pop("min_px_per_mm")]
    params, floor = LeafParams(**leaf_cfg), min(thresholds)
    done = [s for s in stops if s["reached"]]
    level = [undersides(scene, cam, params, floor) for cam in grid]
    cams = [stop_camera(s, intrinsics, ground) for s in done]
    sets = {"grid": best(level, n),
            "reached": best((level[s["point"]] for s in done), n),
            "posed": best((undersides(scene, c, params, floor) for c in cams), n)}
    for exposure in cfg["exposure_s"]:
        sets[f"blurred_{1000 * exposure:.0f}ms"] = best(
            (undersides(scene, c, params, floor,
                        (np.radians(s["peak_omega_deg_s"]), s["peak_speed_m_s"], exposure))
             for c, s in zip(cams, done)), n)
    return {name: {f"{t:g}": {"lower": float((res >= t).mean()),
                              "hidden": float(((res >= t) & (outside < t)).mean())}
                   for t in thresholds}
            for name, res in sets.items()}


def _one(job: tuple) -> list[dict]:
    """Every robot on one ground, and the leaves its photographs see on that seed's trees."""
    cfg, loco, terrain_cfg, seed = job
    points_cfg = loco.get("points", {"crown_radius": 1.8})
    points = photo_points(points_cfg)
    task, nav = TaskParams(**loco.get("task", {})), NavParams(**loco.get("nav", {}))
    planner = PlannerParams(**loco.get("planner", {}))
    terrain = sample_terrain(TerrainParams(**terrain_cfg), seed)
    ground = float(terrain.height(0.0, 0.0))
    runs = {}
    for name in loco["robots"]:
        robot, controller = make_robot(name, loco["robots"][name])
        runs[name] = simulate(robot, controller, terrain, points, task, nav, planner=planner)
    rows = {name: {"seed": seed, "robot": name, "run": {k: r[k] for k in SUMMARY},
                   "valid": r["validity"]["valid"], "ground_at_trunk_m": ground, "leaves": {}} for name, r in runs.items()}
    intrinsics = cfg["camera"]
    grid = undercanopy_views(**points_cfg, **intrinsics)
    floor = min(float(t) for t in cfg["leaves"]["min_px_per_mm"])
    for density in cfg["leaf_area_density"]:
        params = TreeParams(**{**cfg.get("tree", {}), "crown_radius": points_cfg["crown_radius"],
                               "leaf_area_density": density})
        tree = generate_tree(params, seed=seed)
        scene = Scene(tree)
        views = (aerial_views(params.crown_centre, **cfg["views"]["aerial"], **intrinsics)
                 + exterior_views(params.crown_centre, params.crown_radius,
                                  **cfg["views"]["exterior"], **intrinsics))
        leaf_params = LeafParams(n_side=cfg["leaves"]["n_side"],
                                 min_visible_frac=cfg["leaves"]["min_visible_frac"])
        outside = best((undersides(scene, cam, leaf_params, floor) for cam in views),
                       len(tree.leaf_centres))
        for name, r in runs.items():
            rows[name]["leaves"][f"{density:g}"] = {
                "n_leaves": int(len(tree.leaf_centres)),
                "outside": {f"{float(t):g}": float((outside >= float(t)).mean())
                            for t in cfg["leaves"]["min_px_per_mm"]},
                "sets": leaves_seen(tree, r["stops"], grid, cfg, outside, ground)}
    return list(rows.values())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("locomotion_config")
    parser.add_argument("--out", default="results/leaves_seen.jsonl")
    parser.add_argument("--jobs", type=int, default=1, help="grounds at the same time")
    parser.add_argument("--seeds", type=int, nargs="+", help="only these seeds")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if set(cfg) != KEYS:
        raise ValueError(f"config keys must be {sorted(KEYS)}")
    loco = load_config(args.locomotion_config)
    seeds = args.seeds or range(loco["seeds"]["start"], loco["seeds"]["start"] + loco["seeds"]["count"])
    header = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "config_file": Path(args.config).as_posix(),
        "locomotion_config_file": Path(args.locomotion_config).as_posix(),
        "config": cfg,
    }
    jobs = [(cfg, loco, t, seed) for t in loco["terrains"] for seed in seeds]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    start, n = time.time(), 0
    with out.open("a", encoding="utf-8") as fh, ProcessPoolExecutor(args.jobs) as pool:
        for rows in pool.map(_one, jobs):
            for row in rows:
                fh.write(json.dumps({**header, **row}) + "\n")
            fh.flush()
            n += 1
            print(f"{n}/{len(jobs)} grounds, {time.time() - start:.0f} s elapsed", flush=True)
    print(f"run {header['run_id']}: appended {n * len(loco['robots'])} lines to {out}")


if __name__ == "__main__":
    main()
