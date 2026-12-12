"""Render one run to an animated GIF.

    uv run --group locomotion python -m locomotion.render configs/locomotion.yaml \
        --robot hexapod --terrain 3 --seed 0 --out analysis/videos/hexapod_ridged.gif

``--terrain`` is the index of the entry in the config's ``terrains`` list.
``--max-time`` cuts the clip (simulated seconds); ``--speed`` is the playback
speed-up. Needs an OpenGL context.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .control import NavParams
from .models import TerrainParams, sample_terrain
from .run import load_config, make_robot, photo_points
from .sim import TaskParams, simulate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--robot", required=True)
    parser.add_argument("--terrain", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-time", type=float, default=40.0)
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--size", type=int, nargs=2, default=(480, 360))
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    robot, controller = make_robot(args.robot, cfg["robots"][args.robot])
    terrain = sample_terrain(TerrainParams(**cfg["terrains"][args.terrain]), args.seed)
    task, nav = TaskParams(**cfg.get("task", {})), NavParams(**cfg.get("nav", {}))
    points = photo_points(cfg.get("points", {"crown_radius": 1.8}))

    frames, state = [], {"renderer": None, "next": 0.0}
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.0, -0.3, 0.1]
    camera.distance, camera.azimuth, camera.elevation = 5.0, 90.0, -40.0

    class Done(Exception):
        pass

    def on_frame(model, data):
        if state["renderer"] is None:
            state["renderer"] = mujoco.Renderer(model, height=args.size[1], width=args.size[0])
        if data.time > args.max_time + task.warmup:
            raise Done
        if data.time >= state["next"]:
            state["next"] = data.time + args.speed / args.fps
            state["renderer"].update_scene(data, camera)
            frames.append(Image.fromarray(state["renderer"].render()))

    try:
        simulate(robot, controller, terrain, points, task, nav, on_frame=on_frame)
    except Done:
        pass
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)
    print(f"wrote {out}: {len(frames)} frames, {args.speed:g}x speed")


if __name__ == "__main__":
    main()
