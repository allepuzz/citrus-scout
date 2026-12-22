"""Write the robots as data for the interactive 3D page in ``docs/robots``.

    uv run --group locomotion python -m locomotion.export_web configs/locomotion.yaml

The page draws exactly the compiled MuJoCo models: every body, every shape,
every joint with its axis, travel and motor. Nothing is redrawn by hand, so
the page cannot show a joint the simulation does not have.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .models import TerrainParams, build, sample_terrain
from .run import load_config, make_robot
from .validity import PASSIVE_JOINTS, speed_limits

SHAPES = {mujoco.mjtGeom.mjGEOM_SPHERE: "sphere", mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
          mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid", mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
          mujoco.mjtGeom.mjGEOM_BOX: "box"}

ABOUT = {
    "rover": ("Skid-steer rover",
              "Four driven wheels on two rockers. It turns by running one side faster than the other. "
              "A differential ties the rockers together: when one goes up the other goes down, "
              "so all four wheels stay on uneven ground."),
    "steer_rover": ("Steered rover",
                    "Four driven wheels on two rockers, each wheel turning about its own vertical kingpin, "
                    "so the rover points its wheels where it wants to go instead of skidding. "
                    "A differential ties the rockers together: when one goes up the other goes down, "
                    "so all four wheels stay on uneven ground."),
    "hexapod": ("Blind hexapod",
                "The same body, legs and servos as the hexapod. It walks a fixed tripod gait "
                "and has no sense of the ground."),
    "hexapod_touch": ("Hexapod",
                      "Six legs of three servos each: hip yaw, hip pitch and knee. A contact switch in "
                      "each foot and the body's tilt let it bring each foot down until it touches "
                      "and keep the body level."),
}


def _name(model: mujoco.MjModel, kind, index: int) -> str:
    return mujoco.mj_id2name(model, kind, index) or ""


def _role(joint: str) -> tuple[str, str]:
    """(short label, what the joint does) from the joint's name in the model."""
    side = {"fl": "front left", "fr": "front right", "rl": "rear left", "rr": "rear right",
            "l": "left", "r": "right"}
    head, _, tail = joint.partition("_")
    if head == "wheel":
        return f"Wheel, {side[tail]}", "Drive: the wheel turns about its axle."
    if head == "steer":
        return f"Steering, {side[tail]}", "Kingpin: turns the wheel about a vertical axis."
    if head == "rocker":
        return f"Rocker, {side[tail]}", "Passive pivot: the rocker tilts so both its wheels touch the ground."
    for part, label, what in (("coxa", "hip yaw", "Swings the leg forwards and backwards."),
                              ("femur", "hip pitch", "Raises and lowers the leg."),
                              ("tibia", "knee", "Bends the leg to reach in or out.")):
        if joint.startswith(part):
            return f"Leg {int(joint[len(part):]) + 1}, {label}", what
    return joint, ""


def export_robot(name: str, params: dict | None) -> dict:
    robot, _ = make_robot(name, params)
    model, data = build(robot, sample_terrain(TerrainParams(kind="flat"), 0), (0.0, 0.0), 0.0)
    chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    ids = [b for b in range(model.nbody) if model.body_rootid[b] == chassis]
    index = {b: i for i, b in enumerate(ids)}
    limits = speed_limits(robot)
    motor = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
    bodies = []
    for b in ids:
        body = {"name": _name(model, mujoco.mjtObj.mjOBJ_BODY, b),
                "parent": index.get(int(model.body_parentid[b]), -1),
                "pos": model.body_pos[b].round(5).tolist(), "quat": model.body_quat[b].round(6).tolist(),
                "mass": round(float(model.body_mass[b]), 3), "shapes": [], "joint": None}
        if b == chassis:  # the page stands the robot at its resting height, level
            body["pos"], body["quat"] = [0.0, 0.0, round(float(data.xpos[b][2]), 5)], [1.0, 0.0, 0.0, 0.0]
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != b or int(model.geom_type[g]) not in SHAPES:
                continue
            body["shapes"].append({"name": _name(model, mujoco.mjtObj.mjOBJ_GEOM, g),
                                   "type": SHAPES[int(model.geom_type[g])],
                                   "size": model.geom_size[g].round(5).tolist(),
                                   "pos": model.geom_pos[g].round(5).tolist(),
                                   "quat": model.geom_quat[g].round(6).tolist()})
        for j in range(model.njnt):
            if model.jnt_bodyid[j] != b or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            joint_name = _name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            label, what = _role(joint_name)
            joint = {"name": joint_name, "label": label, "what": what,
                     "axis": model.jnt_axis[j].round(6).tolist(), "pos": model.jnt_pos[j].round(5).tolist(),
                     "range": model.jnt_range[j].round(5).tolist() if model.jnt_limited[j] else None,
                     "rest": round(float(data.qpos[model.jnt_qposadr[j]]), 5),
                     "passive": joint_name.startswith(PASSIVE_JOINTS), "motor": None, "coupled": None}
            if j in motor:
                a = motor[j]
                joint["motor"] = {"torque": round(float(model.actuator_forcerange[a, 1]), 3),
                                  "speed": round(float(limits[a]), 3)}
            body["joint"] = joint
        bodies.append(body)
    # Joint couplings, such as the rover's differential: q1 = c0 + c1 * q2.
    for e in range(model.neq):
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        first = _name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.eq_obj1id[e]))
        second = _name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.eq_obj2id[e]))
        c0, c1 = float(model.eq_data[e, 0]), float(model.eq_data[e, 1])
        for body in bodies:
            joint = body["joint"]
            if joint and joint["name"] == first:
                joint["coupled"] = {"to": second, "offset": round(c0, 5), "ratio": round(c1, 5)}
            if joint and joint["name"] == second and c1 != 0:
                joint["coupled"] = {"to": first, "offset": round(-c0 / c1, 5), "ratio": round(1 / c1, 5)}
    sensors = []
    if name == "hexapod_touch":
        for s in range(model.nsite):
            sensors.append({"body": index[int(model.site_bodyid[s])], "pos": model.site_pos[s].round(5).tolist(),
                            "label": "foot contact switch"})
    title, about = ABOUT[name]
    return {"id": name, "title": title, "about": about, "mass": round(float(model.body_subtreemass[chassis]), 2),
            "bodies": bodies, "sensors": sensors}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", default="docs/robots/robots.js")
    parser.add_argument("--robots", nargs="+", default=["hexapod_touch", "steer_rover", "rover"],
                        help="which robots the page shows, in order")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    robots = [export_robot(name, cfg["robots"].get(name)) for name in args.robots]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # A script, not a .json file, so that the page also opens straight from disk.
    out.write_text("window.ROBOTS = " + json.dumps(robots, separators=(",", ":")) + ";\n", encoding="utf-8")
    for r in robots:
        joints = [b["joint"] for b in r["bodies"] if b["joint"]]
        print(f"{r['id']}: {len(r['bodies'])} bodies, {len(joints)} joints, "
              f"{sum(j['motor'] is not None for j in joints)} motors, {r['mass']} kg")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
