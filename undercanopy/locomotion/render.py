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
from .planner import PlannerParams
from .run import load_config, make_robot, photo_points
from .explore import Explorer, ExploreParams
from .photos import LeafPlan, Reveal
from .scenery import tree_scenery
from .sim import TaskParams, simulate
from .style import STYLES, apply_style, set_scene_flags


def random_seed() -> int:
    """A fresh seed, small enough to read in a caption and type back in."""
    return int(np.random.default_rng().integers(1000, 10000))


def setup(cfg: dict, robot_name: str, terrain_index: int, seed: int, leaf_density: float):
    """Everything ``simulate`` needs for one rendered run, scenery included."""
    robot, controller = make_robot(robot_name, cfg["robots"].get(robot_name))  # defaults if not in the config
    terrain = sample_terrain(TerrainParams(**cfg["terrains"][terrain_index]), seed)
    task, nav = TaskParams(**cfg.get("task", {})), NavParams(**cfg.get("nav", {}))
    planner = PlannerParams(**cfg.get("planner", {}))
    points_cfg = cfg.get("points", {"crown_radius": 1.8})
    points = photo_points(points_cfg)
    tree = generate_tree(TreeParams(crown_radius=points_cfg["crown_radius"],
                                    leaf_area_density=leaf_density), seed=seed)
    plan = LeafPlan(tree, points, robot.camera_height)
    scenery = tree_scenery(tree, points, terrain.height, plan.groups)
    return robot, controller, terrain, points, task, nav, planner, scenery, (tree, plan)


def explore_setup(robot, controller, terrain, task, nav, planner, tree, params=None):
    """For an exploring robot: (points, scenery, (tree, plan), explorer).

    The leaf meshes have to be split by which photographs see them before the
    model is built, and an exploring robot chooses its photo positions as it
    goes. So the run is done once without drawing to learn where it stops, and
    the rendered run, which is identical, uses those positions.
    """
    none = np.zeros((0, 2))
    first = simulate(robot, controller, terrain, none, task, nav, planner=planner,
                     explorer=Explorer(tree, params))
    positions = np.array([s.get("xy", (1e3, 1e3)) for s in first["stops"]])
    plan = LeafPlan(tree, positions, robot.camera_height)
    scenery = tree_scenery(tree, none, terrain.height, plan.groups)
    return none, scenery, (tree, plan), Explorer(tree, params)


def leaf_geoms(model: mujoco.MjModel) -> list[int]:
    return [g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("leaves")]


def mark_photos(model: mujoco.MjModel, stops: list[dict], rgb=(0.1, 0.8, 0.2)) -> None:
    """Recolour the marker of every photographed point."""
    for stop in stops:
        if stop["reached"]:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"photo{stop['point']}")
            if gid >= 0:  # an exploring robot has no markers laid out in advance
                model.geom_rgba[gid, :3] = rgb


def add_trail(scene: mujoco.MjvScene, trail: list[np.ndarray], rgb=(1.0, 1.0, 1.0)) -> None:
    for pos in trail:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.015, 0, 0]), pos, np.eye(3).ravel(),
                            np.array([*rgb, 1.0], dtype=np.float32))
        scene.ngeom += 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--robot", required=True)
    parser.add_argument("--terrain", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None,
                        help="ground and tree; a new one is drawn each time if not given")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-time", type=float, default=None, help="cut after this many simulated seconds")
    parser.add_argument("--speed", type=float, default=3.0, help="playback speed-up")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--leaf-density", type=float, default=2.0)
    parser.add_argument("--leaf-alpha", type=float, default=0.45,
                        help="opacity of the leaves in the main view, so the robot shows through")
    parser.add_argument("--style", choices=sorted(STYLES), default="lines")
    parser.add_argument("--explore", action="store_true",
                        help="the robot maps the tree's outline and chooses its own photo positions")
    parser.add_argument("--choose", choices=("nearest", "value"), default="nearest",
                        help="exploring: go to the nearest open edge, or to the most valuable photo")
    parser.add_argument("--orbits", type=float, default=1.0, help="turns of the camera per 100 s simulated")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.seed is None:
        args.seed = random_seed()
        print(f"seed {args.seed}")
    robot, controller, terrain, points, task, nav, planner, scenery, tree = setup(
        cfg, args.robot, args.terrain, args.seed, args.leaf_density)
    explorer = None
    if args.explore:
        points, scenery, tree, explorer = explore_setup(robot, controller, terrain, task, nav,
                                                        planner, tree[0],
                                                        ExploreParams(choose=args.choose))
    width, height = args.size
    inset_size = (width // 3 // 2 * 2, height // 3 // 2 * 2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    as_gif = out.suffix.lower() == ".gif"
    kind = terrain.params.kind
    detail = {"ridged": f"ridges {100 * terrain.params.ridge_height:g} cm", "orchard": "random orchard ground",
              "hose": "flat ground with a hose", "flat": "flat ground"}[kind]
    label = f"{args.robot}{' exploring' if args.explore else ''}, {detail}, seed {args.seed}"
    label += f", leaf density {args.leaf_density:g}"

    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.0, 0.0, 0.7]
    camera.distance, camera.elevation = 7.5, -14.0
    state = {"main": None, "inset": None, "next": 0.0, "writer": None, "n": 0}
    trail, gif_frames = [], []
    style = STYLES[args.style]
    reveal = Reveal(*tree, style, lift=float(terrain.height(0.0, 0.0)))
    try:
        font = ImageFont.truetype("georgia.ttf", size=max(12, height // 34))
    except OSError:
        font = ImageFont.load_default(size=max(12, height // 36))
    line = int(font.size * 1.4)

    class Done(Exception):
        pass

    def on_frame(model, data, stops):
        if state["main"] is None:
            state["main"] = mujoco.Renderer(model, height=height, width=width)
            state["inset"] = mujoco.Renderer(model, height=inset_size[1], width=inset_size[0])
            state["leaves"] = leaf_geoms(model)
            apply_style(model, args.style)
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
        mark_photos(model, stops, style["photo_done"])
        reveal.update(model, data, stops)

        camera.azimuth = 100.0 + 360.0 * args.orbits * t / 100.0
        model.geom_rgba[state["leaves"], 3] = 1.0 if style.get("wireframe") else args.leaf_alpha
        state["main"].update_scene(data, camera)
        set_scene_flags(state["main"].scene, style)
        if explorer is not None:
            explorer.draw(state["main"].scene, terrain.height, style.get("leaf_outside", (0.5, 0.5, 0.5)),
                          style["trail"])
        add_trail(state["main"].scene, trail, style["trail"])
        reveal.draw(state["main"].scene, data, style["trail"])
        frame = Image.fromarray(state["main"].render())
        reveal.overlay(ImageDraw.Draw(frame), state["main"].scene, (width, height))
        model.geom_rgba[state["leaves"], 3] = 1.0
        state["inset"].update_scene(data, "up")
        set_scene_flags(state["inset"].scene, style)
        inset = Image.fromarray(state["inset"].render())

        frame.paste(inset, (width - inset_size[0] - 12, 12))
        draw = ImageDraw.Draw(frame)
        flash = reveal.flashing(data)
        draw.rectangle([width - inset_size[0] - 12, 12, width - 12, 12 + inset_size[1]],
                       outline=style["text"], width=8 if flash else 2)
        worth = "" if explorer is None or explorer.last_value is None else (
            f" (value {explorer.last_value:.2f})")
        caption = (f"photo {reveal.n_photos}{worth}: +{reveal.last_new_leaves} leaf undersides, "
                   f"+{reveal.last_new} lemons" if flash
                   else "robot camera, looking up")
        x = min(width - inset_size[0] - 4, width - 12 - int(draw.textlength(caption, font=font)))
        draw.text((x, 14 + inset_size[1]), caption,
                  fill=style["text"], font=font)
        done = sum(s["reached"] for s in stops)
        draw.text((14, 12), label, fill=style["text"], font=font)
        total = f"/{len(points)}" if explorer is None else ""
        draw.text((14, 12 + line), f"t = {t:5.1f} s   photos {done}{total}   {args.speed:g}x speed",
                  fill=style["text"], font=font)
        if explorer is not None:
            left = len(explorer.frontier())
            status = (f"mapping the tree's outline: {left} open edges left" if left
                      else "the tree's outline is closed")
            if args.choose == "value":
                status = "going where a photo is worth most"
            if left and explorer.next_value is not None:
                status += f"   next photo's value {explorer.next_value:.2f}"
            draw.text((14, 12 + 2 * line), status, fill=style["text"], font=font)
        n = reveal.counts
        rows = ((style.get("leaf_outside", style["text"]),
                 f"leaf undersides seen from outside the crown: {n['leaves_outside_pct']:.0f} %"),
                (style.get("leaf_found", style["text"]),
                 f"added by the robot's photos: +{n['leaves_found_pct']:.0f} %"),
                (style.get("fruit_found", style["text"]),
                 f"hidden lemons found: {n['found']} of {n['total'] - n['outside']}"),
                (style.get("fruit_found", style["text"]),
                 f"hidden lemons still to find: {n['hidden']}"))
        for k, (rgb, text) in enumerate(rows):
            colour = tuple(int(255 * c) for c in rgb) if isinstance(rgb[0], float) else rgb
            y = height - 14 - (len(rows) - k) * line
            box = [14, y + line // 4, 14 + line // 2, y + 3 * line // 4]
            if k == len(rows) - 1:  # a ring, as on the tree
                draw.ellipse(box, outline=colour, width=2)
            else:
                draw.ellipse(box, fill=colour)
            draw.text((14 + line, y), text, fill=style["text"], font=font)
        state["n"] += 1
        if as_gif:
            gif_frames.append(frame)
        else:
            state["writer"].send(np.asarray(frame).tobytes())

    try:
        results = simulate(robot, controller, terrain, points, task, nav, on_frame=on_frame,
                           scenery=scenery, planner=planner, build_options={"look": style["look"]},
                           explorer=explorer)
        print(f"reached {results['n_reached']}/{results['n_points']} in {results['route_time_s']:.0f} s")
        failed = [name for name, ok in results["validity"]["checks"].items() if not ok]
        print("validity: " + ("all checks passed" if not failed else "FAILED " + ", ".join(failed)))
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
