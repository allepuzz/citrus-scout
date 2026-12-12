"""Looks for rendered runs. A style never touches the physics.

``colour`` is the plain look. ``nous`` is monochrome on warm paper with the
fruit as the only colour: ink #0c0b09, paper #f4f1eb, greys #7a7570 and #c8c3bb.
"""

from __future__ import annotations

import mujoco
import numpy as np

INK, RULE, GREY, GREY_LIGHT = (0.047, 0.043, 0.035), (0.18, 0.169, 0.149), (0.478, 0.459, 0.439), (0.784, 0.765, 0.733)
PAPER, CREAM, CREAM_DARK = (0.957, 0.945, 0.922), (0.929, 0.914, 0.878), (0.867, 0.847, 0.812)
LEMON = (0.96, 0.80, 0.05)

STYLES = {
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
    for g in range(model.ngeom):
        rgb = model.geom_rgba[g, :3].copy()
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if _is_yellow(rgb):
            model.geom_rgba[g, :3] = LEMON
        elif geom_name.startswith("photo"):
            model.geom_rgba[g, :3] = style["photo_pending"]
        elif model.geom_bodyid[g] in robot_bodies:
            slim = model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER)
            model.geom_rgba[g, :3] = GREY if slim else INK
        else:
            lum = float(rgb @ [0.3, 0.59, 0.11])
            # Stretch towards the paper so that dark greens read as mid greys.
            grey = min(1.0, 0.12 + 1.5 * lum)
            model.geom_rgba[g, :3] = grey * np.array([1.0, 0.985, 0.96])
    return style
