"""Looks for rendered runs. A style never touches the physics.

``lines`` is a line drawing: white wireframes on a black ground, with the fruit
as the only colour. ``nous`` is monochrome on warm paper, again with yellow
fruit: ink #0c0b09, paper #f4f1eb, greys #7a7570 and #c8c3bb. ``colour`` is the
plain look.
"""

from __future__ import annotations

import mujoco
import numpy as np

INK, RULE, GREY, GREY_LIGHT = (0.047, 0.043, 0.035), (0.18, 0.169, 0.149), (0.478, 0.459, 0.439), (0.784, 0.765, 0.733)
PAPER, CREAM, CREAM_DARK = (0.957, 0.945, 0.922), (0.929, 0.914, 0.878), (0.867, 0.847, 0.812)
LEMON = (0.96, 0.80, 0.05)

NIGHT, LINE = (0.078, 0.071, 0.063), (0.94, 0.925, 0.89)  # the blog's dark theme

STYLES = {
    "lines": {
        "look": {"sky1": NIGHT, "sky2": NIGHT, "soil1": NIGHT, "soil2": NIGHT,
                 "wire_terrain": 0.175, "flat_light": True},
        "mono": True,
        "wireframe": True,
        "text": tuple(int(255 * c) for c in LINE),
        "trail": LINE,
        "photo_done": LINE,
        "photo_pending": (0.35, 0.34, 0.33),
        "leaf_outside": (0.42, 0.41, 0.40),  # underside seen from outside the crown
        "leaf_hidden": (0.21, 0.205, 0.20),  # underside seen by nobody yet
        "leaf_found": LINE,  # underside found by the robot's photographs
        "fruit_outside": (0.62, 0.61, 0.59),  # seen from outside the crown
        "fruit_hidden": (0.36, 0.35, 0.34),  # seen by nobody yet
        "fruit_found": (1.0, 0.84, 0.0),  # found by the robot's photographs
        "robot": (LINE, LINE),  # (bodies, slim parts)
        "leaves": ((0.30, 0.295, 0.285), (0.40, 0.39, 0.38), (0.50, 0.49, 0.47)),
        "terrain": (0.27, 0.265, 0.255),
        "other": (0.62, 0.61, 0.59),
    },
    "colour": {
        "look": {},  # the defaults of models.build
        "mono": False,
        "text": (20, 20, 20),
        "trail": (1.0, 1.0, 1.0),
        "photo_done": (0.1, 0.8, 0.2),
    },
    "nous": {
        "look": {"sky1": PAPER, "sky2": PAPER, "soil1": CREAM, "soil2": CREAM_DARK},
        "mono": True,
        "text": tuple(int(255 * c) for c in INK),
        "trail": INK,
        "photo_done": INK,
        "photo_pending": GREY,
        "robot": (INK, GREY),
    },
}


def _is_yellow(rgb: np.ndarray) -> bool:
    return rgb[0] > 0.8 and rgb[1] > 0.7 and rgb[2] < 0.3


def apply_style(model: mujoco.MjModel, name: str) -> dict:
    """Recolour a compiled model in place and return the style.

    In a mono style every geom becomes a warm grey of its own brightness, the
    robot is drawn in ink and mid grey, and anything yellow stays yellow.
    """
    style = STYLES[name]
    if not style["mono"]:
        return style
    chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    robot_bodies = {b for b in range(model.nbody) if model.body_rootid[b] == chassis}
    body_rgb, slim_rgb = style["robot"]
    for g in range(model.ngeom):
        rgb = model.geom_rgba[g, :3].copy()
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        # Fruit on the tree keeps its colour; lemons fallen on the ground are just clutter.
        if _is_yellow(rgb) and (geom_name.startswith("fruit") or "other" not in style):
            new = LEMON
        elif geom_name.startswith("photo"):
            new = style["photo_pending"]
        elif model.geom_bodyid[g] in robot_bodies:
            slim = model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER)
            new = slim_rgb if slim else body_rgb
        elif geom_name.startswith("leaves") and "leaves" in style:
            new = style["leaves"][int(geom_name[6:]) % len(style["leaves"])]
        elif geom_name == "terrain_wire" and "terrain" in style:
            new = style["terrain"]
        elif "other" in style:
            new = style["other"]
        else:
            lum = float(rgb @ [0.3, 0.59, 0.11])
            # Stretch towards the paper so that dark greens read as mid greys.
            new = min(1.0, 0.12 + 1.5 * lum) * np.array([1.0, 0.985, 0.96])
        model.geom_rgba[g, :3] = new
    return style


def set_scene_flags(scene: mujoco.MjvScene, style: dict) -> None:
    """Wireframe styles draw edges only and cast no shadows."""
    if style.get("wireframe"):
        scene.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = 1
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
