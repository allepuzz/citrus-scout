"""CLI: YAML config -> one line appended to a results .jsonl.

    uv run python -m undercanopy.run configs/sanity.yaml

The line holds the full resolved config, the seed, the git commit and the
results, so any number can be traced back to what produced it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .camera import Camera
from .tree import Tree, TreeParams, generate_tree
from .visibility import Scene, VisibilityParams, visible_fruits


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    unknown = set(cfg) - {"seed", "tree", "camera", "visibility"}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if "seed" not in cfg or "camera" not in cfg:
        raise ValueError("config needs at least 'seed' and 'camera'")
    return cfg


def build(cfg: dict) -> tuple[Tree, Camera, VisibilityParams]:
    """Turn a config dict into objects. Unknown parameter names raise TypeError."""
    tree = generate_tree(TreeParams(**cfg.get("tree", {})), seed=int(cfg["seed"]))
    cam_cfg = dict(cfg["camera"])
    camera = Camera.look_at(cam_cfg.pop("position"), cam_cfg.pop("target"), **cam_cfg)
    return tree, camera, VisibilityParams(**cfg.get("visibility", {}))


def evaluate(tree: Tree, camera: Camera, vis: VisibilityParams) -> tuple[np.ndarray, dict]:
    visible = visible_fruits(Scene(tree), camera, vis)
    interior = tree.fruit_is_interior
    n = len(visible)
    results = {
        "n_leaves": int(len(tree.leaf_centres)),
        "n_fruits": int(n),
        "n_visible": int(visible.sum()),
        "visible_frac": float(visible.mean()) if n else None,
        "n_interior": int(interior.sum()),
        "n_interior_visible": int((visible & interior).sum()),
        "n_shell": int((~interior).sum()),
        "n_shell_visible": int((visible & ~interior).sum()),
    }
    return visible, results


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
    parser.add_argument("--seed", type=int, help="override the seed in the config")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    tree, camera, vis = build(cfg)
    _, results = evaluate(tree, camera, vis)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "config_file": str(args.config),
        "seed": tree.seed,
        "tree": tree.describe(),
        "camera": camera.describe(),
        "visibility": vis.describe(),
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    print(json.dumps(results, indent=2))
    print(f"appended to {out}")


if __name__ == "__main__":
    main()
