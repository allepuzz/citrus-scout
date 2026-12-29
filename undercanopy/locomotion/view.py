"""Watch a run in MuJoCo's interactive window and move around it freely.

    uv run --group locomotion python -m locomotion.view configs/locomotion.yaml --robot hexapod --terrain 0

Left drag rotates, right drag pans, scroll zooms; double-click a body and
Ctrl+drag pushes it. The run plays in real time (``--speed`` changes that) and
the window stays open at the end until it is closed.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer

from .photos import Reveal
from .render import leaf_geoms, mark_photos, random_seed, setup
from .style import STYLES, apply_style, set_scene_flags
from .run import load_config
from .sim import simulate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--robot", required=True)
    parser.add_argument("--terrain", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None,
                        help="ground and tree; a new one is drawn each time if not given")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--leaf-density", type=float, default=2.0)
    parser.add_argument("--leaf-alpha", type=float, default=0.45)
    parser.add_argument("--style", choices=sorted(STYLES), default="lines")
    parser.add_argument("--close-after", type=float, default=None,
                        help="close the window after this many simulated seconds (for testing)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.seed is None:
        args.seed = random_seed()
        print(f"seed {args.seed}")
    robot, controller, terrain, points, task, nav, planner, scenery, tree = setup(
        cfg, args.robot, args.terrain, args.seed, args.leaf_density)
    state = {"viewer": None, "wall": None}
    reveal = Reveal(*tree, STYLES[args.style], lift=float(terrain.height(0.0, 0.0)))

    class Closed(Exception):
        pass

    def on_frame(model, data, stops):
        if state["viewer"] is None:
            apply_style(model, args.style)
            wire = STYLES[args.style].get("wireframe")
            model.geom_rgba[leaf_geoms(model), 3] = 1.0 if wire else args.leaf_alpha
            state["viewer"] = mujoco.viewer.launch_passive(model, data, show_left_ui=False,
                                                           show_right_ui=False)
            with state["viewer"].lock():
                # Nothing but the model: no contact points, forces, frames or labels.
                state["viewer"].opt.flags[:] = 0
                state["viewer"].opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = 1
                state["viewer"].opt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 1
                state["viewer"].opt.geomgroup[3] = 0
                set_scene_flags(state["viewer"].user_scn, STYLES[args.style])
            cam = state["viewer"].cam
            cam.lookat[:] = [0.0, 0.0, 0.7]
            cam.distance, cam.azimuth, cam.elevation = 7.5, 100.0, -14.0
            state["wall"] = time.time() - data.time / args.speed
        viewer = state["viewer"]
        if not viewer.is_running() or (args.close_after and data.time > args.close_after):
            raise Closed
        mark_photos(model, stops, STYLES[args.style]["photo_done"])
        with viewer.lock():
            reveal.update(model, data, stops)
            viewer.user_scn.ngeom = 0
            reveal.draw(viewer.user_scn, data, STYLES[args.style]["trail"])
        viewer.sync()
        time.sleep(max(0.0, state["wall"] + data.time / args.speed - time.time()))

    try:
        results = simulate(robot, controller, terrain, points, task, nav, on_frame=on_frame,
                           scenery=scenery, planner=planner,
                           build_options={"look": STYLES[args.style]["look"]})
        print(f"reached {results['n_reached']}/{results['n_points']} in {results['route_time_s']:.0f} s")
        failed = [name for name, ok in results["validity"]["checks"].items() if not ok]
        print("validity: " + ("all checks passed" if not failed else "FAILED " + ", ".join(failed)))
        while state["viewer"].is_running():
            time.sleep(0.05)
    except Closed:
        pass
    finally:
        if state["viewer"] is not None:
            state["viewer"].close()


if __name__ == "__main__":
    main()
