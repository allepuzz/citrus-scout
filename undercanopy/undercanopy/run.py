"""CLI: YAML config -> lines appended to a results .jsonl.

    uv run python -m undercanopy.run configs/sanity.yaml
    uv run python -m undercanopy.run configs/h1_sweep.yaml --out results/h1_sweep.jsonl

Two kinds of config:

* single view (has a ``camera`` block with position and target): one tree, one
  camera, one line;
* view sets (has a ``views`` block): every combination of the ``sweep`` values
  times every seed, one line per tree.

Each line holds the resolved config, the seed, the git commit, a run id shared
by all lines of one invocation, and the results.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .camera import (
    Camera,
    aerial_views,
    exterior_views,
    trunk_upward_views,
    undercanopy_views,
)
from .leaves import LeafParams, best_resolution, coverage
from .tree import Tree, TreeParams, generate_tree
from .visibility import Scene, VisibilityParams, gap_fraction, visible_from_any, visible_fruits

SINGLE_KEYS = {"seed", "tree", "camera", "visibility"}
SWEEP_KEYS = {"seeds", "tree", "camera", "views", "gap_fraction", "visibility", "leaves", "sweep"}
VIEW_SETS = ("aerial", "exterior", "undercanopy")


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    allowed = SWEEP_KEYS if "views" in cfg else SINGLE_KEYS
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return cfg


# --------------------------------------------------------------------------- single view


def build(cfg: dict) -> tuple[Tree, Camera, VisibilityParams]:
    """Turn a single-view config into objects. Unknown parameter names raise TypeError."""
    tree = generate_tree(TreeParams(**cfg.get("tree", {})), seed=int(cfg["seed"]))
    cam_cfg = dict(cfg["camera"])
    camera = Camera.look_at(cam_cfg.pop("position"), cam_cfg.pop("target"), **cam_cfg)
    return tree, camera, VisibilityParams(**cfg.get("visibility", {}))


def evaluate(tree: Tree, camera: Camera, vis: VisibilityParams) -> tuple[np.ndarray, dict]:
    visible = visible_fruits(Scene(tree), camera, vis)
    return visible, {"n_leaves": int(len(tree.leaf_centres)), **_count(tree, visible)}


def _count(tree: Tree, visible: np.ndarray) -> dict:
    interior = tree.fruit_is_interior
    n = len(visible)
    return {
        "n_fruits": int(n),
        "n_visible": int(visible.sum()),
        "visible_frac": float(visible.mean()) if n else None,
        "n_interior": int(interior.sum()),
        "n_interior_visible": int((visible & interior).sum()),
        "n_shell": int((~interior).sum()),
        "n_shell_visible": int((visible & ~interior).sum()),
    }


# --------------------------------------------------------------------------- view sets


def build_view_sets(views_cfg: dict, params: TreeParams, intrinsics: dict) -> dict[str, list[Camera]]:
    """The three view sets for a tree of the given geometry."""
    unknown = set(views_cfg) - set(VIEW_SETS)
    if unknown:
        raise ValueError(f"unknown view sets: {sorted(unknown)}")
    centre = params.crown_centre
    return {
        "aerial": aerial_views(centre, **views_cfg.get("aerial", {}), **intrinsics),
        "exterior": exterior_views(
            centre, params.crown_radius, **views_cfg.get("exterior", {}), **intrinsics
        ),
        "undercanopy": undercanopy_views(
            params.crown_radius, **views_cfg.get("undercanopy", {}), **intrinsics
        ),
    }


def evaluate_view_sets(tree: Tree, cfg: dict) -> dict:
    """Fruit seen by each view set and by their unions, plus the trunk gap fraction."""
    intrinsics = cfg.get("camera", {})
    vis = VisibilityParams(**cfg.get("visibility", {}))
    sets = build_view_sets(cfg["views"], tree.params, intrinsics)
    scene = Scene(tree)
    seen = {name: visible_from_any(scene, cams, vis) for name, cams in sets.items()}
    seen["aerial+exterior"] = seen["aerial"] | seen["exterior"]
    seen["all"] = seen["aerial+exterior"] | seen["undercanopy"]

    gap_cfg = dict(cfg.get("gap_fraction", {}))
    grid = tuple(gap_cfg.pop("grid", (96, 54)))
    gap_cams = trunk_upward_views(**gap_cfg, **intrinsics)
    gaps = [gap_fraction(scene, cam, grid) for cam in gap_cams]

    outside, everything = seen["aerial+exterior"], seen["all"]
    n = len(everything)
    leaves = _leaf_results(scene, sets, cfg["leaves"]) if "leaves" in cfg else None
    return {
        **({"leaves": leaves} if leaves is not None else {}),
        "n_leaves": int(len(tree.leaf_centres)),
        "n_views": {name: len(cams) for name, cams in sets.items()},
        "sets": {name: _count(tree, mask) for name, mask in seen.items()},
        # Percentage points of fruit that only the under-canopy views see.
        "undercanopy_gain_pp": float(100 * (everything.sum() - outside.sum()) / n) if n else None,
        "trunk_gap_fraction": float(np.mean(gaps)),
        "trunk_gap_fraction_per_view": [float(g) for g in gaps],
    }


def _leaf_results(scene: Scene, sets: dict[str, list[Camera]], leaf_cfg: dict) -> dict:
    """Leaf sides seen by each view set and by their unions, per resolution threshold."""
    leaf_cfg = dict(leaf_cfg)
    thresholds = [float(t) for t in leaf_cfg.pop("min_px_per_mm")]
    params = LeafParams(**leaf_cfg)
    best = {name: best_resolution(scene, cams, params, floor=min(thresholds))
            for name, cams in sets.items()}
    best["aerial+exterior"] = np.maximum(best["aerial"], best["exterior"])
    best["all"] = np.maximum(best["aerial+exterior"], best["undercanopy"])
    tree = scene.tree
    return {
        "n_interior": int(tree.leaf_is_interior.sum()),
        "params": params.describe(),
        "sets": {name: {f"{t:g}": coverage(tree, b, t) for t in thresholds}
                 for name, b in best.items()},
    }


def sweep_points(cfg: dict) -> list[dict]:
    """Cartesian product of the ``sweep`` lists, as dicts of TreeParams overrides."""
    sweep = cfg.get("sweep", {})
    names = list(sweep)
    return [dict(zip(names, values)) for values in itertools.product(*(sweep[n] for n in names))]


def seeds_of(cfg: dict) -> list[int]:
    s = cfg["seeds"]
    return list(range(int(s["start"]), int(s["start"]) + int(s["count"])))


# --------------------------------------------------------------------------- output


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", default="results/results.jsonl")
    parser.add_argument("--seed", type=int, help="single-view configs: override the seed")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    header = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "config_file": Path(args.config).as_posix(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if "views" not in cfg:
        if args.seed is not None:
            cfg["seed"] = args.seed
        tree, camera, vis = build(cfg)
        _, results = evaluate(tree, camera, vis)
        record = {**header, "seed": tree.seed, "tree": tree.describe(),
                  "camera": camera.describe(), "visibility": vis.describe(), "results": results}
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        print(json.dumps(results, indent=2))
        print(f"appended 1 line to {out}")
        return

    points, seeds = sweep_points(cfg), seeds_of(cfg)
    static = {k: cfg.get(k, {}) for k in ("camera", "views", "gap_fraction", "visibility", "leaves") if k in cfg or k != "leaves"}
    start = time.time()
    with out.open("a", encoding="utf-8") as fh:
        for i, point in enumerate(points):
            params = TreeParams(**{**cfg.get("tree", {}), **point})
            for seed in seeds:
                tree = generate_tree(params, seed=seed)
                record = {**header, "seed": seed, "sweep_point": point, "tree": tree.describe(),
                          **static, "results": evaluate_view_sets(tree, cfg)}
                fh.write(json.dumps(record) + "\n")
            fh.flush()
            print(f"[{i + 1}/{len(points)}] {point} done, {time.time() - start:.0f} s elapsed")
    print(f"run {header['run_id']}: appended {len(points) * len(seeds)} lines to {out}")


if __name__ == "__main__":
    main()
