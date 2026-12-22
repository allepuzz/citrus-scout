"""Render one full run to a video (.mp4) or an animated .gif.

    uv run --group locomotion python -m locomotion.render configs/locomotion.yaml \\
        --robot hexapod --terrain 0 --out analysis/videos/hexapod_flat.mp4

``--terrain`` is the index of the entry in the config's ``terrains`` list. The
main view orbits the tree once over the clip; the inset is the robot's own
upward camera. Photo markers turn green when their picture is taken and the
robot leaves a trail. The tree is scenery: it does not change the physics.
Needs an OpenGL context.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from undercanopy.tree import TreeParams, generate_tree

from .control import NavParams
from .models import TerrainParams, sample_terrain
from .run import load_config, make_robot, photo_points
from .scenery import tree_scenery
from .sim import TaskParams, simulate


def setup(cfg: dict, robot_name: str, terrain_index: int, seed: int, leaf_density: float):
    """Everything ``simulate`` needs for one rendered run, scenery included."""
    robot, controller = make_robot(robot_name, cfg["robots"][robot_name])
    terrain = sample_terrain(TerrainParams(**cfg["terrains"][terrain_index]), seed)
    task, nav = TaskParams(**cfg.get("task", {})), NavParams(**cfg.get("nav", {}))
    points_cfg = cfg.get("points", {"crown_radius": 1.8})
    points = photo_points(points_cfg)
    tree = generate_tree(TreeParams(crown_radius=points_cfg["crown_radius"],
                                    leaf_area_density=leaf_density), seed=seed)
    scenery = tree_scenery(tree, points, terrain.height)
    return robot, controller, terrain, points, task, nav, scenery


def mark_photos(model: mujoco.MjModel, stops: list[dict]) -> None:
    """Turn the marker of every photographed point green."""
    for stop in stops:
        if stop["reached"]:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"photo{stop['point']}")
            model.geom_rgba[gid] = [0.1 , 0.8, 0.2, 1]


def add_trail(scene: mujoco.MjvScene, trail: list[np.ndarray]) -> None:
    for pos in trail:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.015, 0, 0]), pos, np.eye(3).ravel(),
                            np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32))
        scene.ngeom += 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--robot", required=True)
    parser.add_argument("--terrain", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-time", type=float, default=None, help="cut after this many simulated seconds")
    parser.add_argument("--speed", type=float, default=3.0, help="playback speed-up")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--leaf-density", type=float, default=2.0)
    parser.add_argument("--leaf-alpha", type=float, default=0.45,
                        help="opacity of the leaves in the main view, so the robot shows through")
    parser.add_argument("--orbits", type=float, default=1.0, help="turns of the camera per 100 s simulated")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    robot, controller, terrain, points, task, nav, scenery = setup(
        cfg, args.robot, args.terrain, args.seed, args.leaf_density)
    width, height = args.size
    inset_size = (width // 3 // 2 * 2, height // 3 // 2 * 2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    as_gif = out.suffix.lower() == ".gif"
    label = f"{args.robot}, {cfg['terrains'][args.terrain]}".replace("{", "").replace("}", "").replace("'", "")

    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.0, 0.0, 0.7]
    camera.distance, camera.elevation = 7.5, -14.0
    state = {"main": None, "inset": None, "next": 0.0, "writer": None, "n": 0}
    trail, gif_frames = [], []
    font = ImageFont.load_default(size=max(12, height // 36))
    line = int(font.size * 1.4)

    class Done(Exception):
        pass

    def on_frame(model, data, stops):
        if state["main"] is None:
            state["main"] = mujoco.Renderer(model, height=height, width=width)
            state["inset"] = mujoco.Renderer(model, height=inset_size[1], width=inset_size[0])
            state["leaves"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "leaves")
            if not as_gif:
                import imageio_ffmpeg
                state["writer"] = imageio_ffmpeg.write_frames(
                    str(out), (width, height), fps=args.fps, quality=5, macro_block_size=2)
                state["writer"].send(None)
        t = data.time - task.warmup
        if args.max_time is not None and t > args.max_time:
            raise Done
        if t < 0 or data.time < state["next"]:
            return
        state["next"] = data.time + args.speed / args.fps
        pos = data.body("chassis").xpos.copy()
        if not trail or np.linalg.norm(pos - trail[-1]) > 0.05:
            trail.append(pos)
        mark_photos(model, stops)

        camera.azimuth = 100.0 + 360.0 * args.orbits * t / 100.0
        model.geom_rgba[state["leaves"], 3] = args.leaf_alpha
        state["main"].update_scene(data, camera)
        add_trail(state["main"].scene, trail)
        frame = Image.fromarray(state["main"].render())
        model.geom_rgba[state["leaves"], 3] = 1.0
        state["inset"].update_scene(data, "up")
        inset = Image.fromarray(state["inset"].render())

        frame.paste(inset, (width - inset_size[0] - 12, 12))
        draw = ImageDraw.Draw(frame)
        draw.rectangle([width - inset_size[0] - 12, 12, width - 12, 12 + inset_size[1]],
                       outline=(255, 255, 255), width=2)
        draw.text((width - inset_size[0] - 4, 14 + inset_size[1]), "robot camera, looking up",
                  fill=(20, 20, 20), font=font)
        done = sum(s["reached"] for s in stops)
        draw.text((14, 12), label, fill=(20, 20, 20), font=font)
        draw.text((14, 12 + line), f"t = {t:5.1f} s   photos {done}/{len(points)}   {args.speed:g}x speed",
                  fill=(20, 20, 20), font=font)
        state["n"] += 1
        if as_gif:
            gif_frames.append(frame)
        else:
            state["writer"].send(np.asarray(frame).tobytes())

    try:
        results = simulate(robot, controller, terrain, points, task, nav, on_frame=on_frame,
                           scenery=scenery)
        print(f"reached {results['n_reached']}/{results['n_points']} in {results['route_time_s']:.0f} s")
    except Done:
        pass
    if as_gif:
        gif_frames[0].save(out, save_all=True, append_images=gif_frames[1:],
                           duration=int(1000 / args.fps), loop=0)
    else:
        state["writer"].close()
    print(f"wrote {out}: {state['n']} frames, {state['n'] / args.fps:.0f} s of video")


if __name__ == "__main__":
    main()
