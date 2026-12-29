"""What the robot's photographs add, shown on the tree.

Before the robot starts, each leaf underside and each fruit is either seen by
the views from outside the crown (the aerial and exterior sets of the leaf
study) or hidden from them. Each photograph the robot takes lights up the
hidden ones it sees. "Seen" means the same as in ``undercanopy``: found by ray
casting, and for a leaf underside at 0.5 px/mm or better.

The tree stands on the ground at its trunk (``lift``), like the trunk of the
terrain. Two simplifications, both about where the camera is. Fruit is tested
from the camera's true position, taken as level. Leaves have to be split into meshes
before the run, so they are tested from the planned photo point at the camera
height above flat ground; the robot stops within its reach tolerance of it.
Nothing here feeds back into the simulation.

In a video each fruit is also drawn flat on top of the frame, so that it shows
through the leaves: a filled dot once the robot has found it, a ring while it
is still to be found, a small grey dot if it was seen from outside anyway.
"""

from __future__ import annotations

import mujoco
import numpy as np

from undercanopy.camera import Camera, aerial_views, exterior_views, upward_camera
from undercanopy.leaves import LOWER, observe_leaves
from undercanopy.tree import Tree
from undercanopy.visibility import Scene, visible_from_any, visible_fruits

INTRINSICS = {"hfov_deg": 66.0, "width": 4608, "height": 2592}  # as in configs/leaf_sweep.yaml
LEAF_THRESHOLD = 0.5  # px/mm


def outside_views(tree: Tree) -> list[Camera]:
    centre = tree.params.crown_centre
    return (aerial_views(centre, **INTRINSICS)
            + exterior_views(centre, tree.params.crown_radius, **INTRINSICS))


def leaves_added(tree: Tree, positions: np.ndarray, camera_height: float = 0.30) -> np.ndarray:
    """Leaf undersides hidden from outside that each photograph, in order, is the first to see."""
    scene = Scene(tree)
    seen = np.zeros(len(tree.leaf_centres), dtype=bool)
    for cam in outside_views(tree):
        seen |= observe_leaves(scene, cam, floor=LEAF_THRESHOLD)[LOWER] >= LEAF_THRESHOLD
    added = []
    for x, y in positions:
        cam = upward_camera(x, y, camera_height, **INTRINSICS)
        new = (observe_leaves(scene, cam, floor=LEAF_THRESHOLD)[LOWER] >= LEAF_THRESHOLD) & ~seen
        seen |= new
        added.append(int(new.sum()))
    return np.array(added)


def project(points: np.ndarray, position: np.ndarray, forward: np.ndarray, up: np.ndarray,
            focal_px: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel (x, y) of world points for a pinhole camera, and their depth along ``forward``.

    ``size`` is (width, height). Points behind the camera get a depth <= 0.
    """
    forward, up = forward / np.linalg.norm(forward), up / np.linalg.norm(up)
    right = np.cross(forward, up)
    d = np.asarray(points, dtype=float) - position
    depth = d @ forward
    safe = np.where(depth > 1e-9, depth, np.inf)
    x = size[0] / 2 + focal_px * (d @ right) / safe
    y = size[1] / 2 - focal_px * (d @ up) / safe
    return np.column_stack([x, y]), depth


class LeafPlan:
    """Which photo points see each leaf underside, and the leaf sets that share an answer.

    ``groups[k]`` are leaf indices; ``outside[k]`` says the set is seen from
    outside the crown; ``points[k]`` are the photo points that see it.
    """

    def __init__(self, tree: Tree, points: np.ndarray, camera_height: float = 0.30):
        scene = Scene(tree)
        n = len(tree.leaf_centres)
        outside = np.zeros(n, dtype=bool)
        for cam in outside_views(tree):
            outside |= observe_leaves(scene, cam, floor=LEAF_THRESHOLD)[LOWER] >= LEAF_THRESHOLD
        seen = np.zeros((len(points), n), dtype=bool)
        for i, (x, y) in enumerate(points):
            cam = upward_camera(x, y, camera_height, **INTRINSICS)
            seen[i] = observe_leaves(scene, cam, floor=LEAF_THRESHOLD)[LOWER] >= LEAF_THRESHOLD
        seen &= ~outside
        rows = np.column_stack([outside, seen.T])
        keys, inverse, counts = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        # A mesh of one flat leaf is not a valid mesh. Move a lone leaf into a larger
        # set lit by a subset of its own points (so it never lights up wrongly), or,
        # failing that, into the set nobody sees.
        never = int(np.flatnonzero(~keys.any(axis=1))[0]) if (~keys.any(axis=1)).any() else None
        for k in np.flatnonzero(counts == 1):
            fits = [j for j in np.flatnonzero(counts >= 2)
                    if keys[j].any() and not (keys[j] & ~keys[k]).any()]
            target = fits[0] if fits else never
            if target is not None:
                inverse[inverse == k] = target
        used = [k for k in range(len(keys)) if (inverse == k).any()]
        self.groups = [np.flatnonzero(inverse == k) for k in used]
        self.outside = np.array([bool(keys[k, 0]) for k in used])
        self.points = [set(np.flatnonzero(keys[k, 1:]).tolist()) for k in used]
        self.sizes = np.array([len(g) for g in self.groups])
        self.n_leaves = n


class Reveal:
    def __init__(self, tree: Tree, plan: LeafPlan, style: dict, flash_time: float = 1.5,
                 reach: float = 2.2, lift: float = 0.0):
        self.tree, self.scene, self.plan = tree, Scene(tree), plan
        self.lift = np.array([0.0, 0.0, lift])  # the tree's ground above z = 0
        self.outside = visible_from_any(self.scene, outside_views(tree))
        self.leaf_found = np.zeros(len(plan.groups), dtype=bool)
        self.leaf_colours = {"outside": style.get("leaf_outside", (0.45, 0.45, 0.45)),
                             "hidden": style.get("leaf_hidden", (0.22, 0.22, 0.22)),
                             "found": style.get("leaf_found", (1.0, 1.0, 1.0))}
        self.last_new_leaves, self.n_stops = 0, 0
        self.found = np.zeros(len(self.outside), dtype=bool)
        self.colours = {"outside": style.get("fruit_outside", (0.75, 0.75, 0.75)),
                        "hidden": style.get("fruit_hidden", (0.35, 0.35, 0.35)),
                        "found": style.get("fruit_found", (1.0, 0.84, 0.0))}
        self.flash_time, self.reach = flash_time, reach
        self.n_photos, self.last_new, self.last_time, self.last_camera = 0, 0, -np.inf, None
        self.geoms = None

    @property
    def counts(self) -> dict:
        plan = self.plan
        return {"total": int(len(self.outside)), "outside": int(self.outside.sum()),
                "found": int(self.found.sum()),
                "hidden": int((~self.outside & ~self.found).sum()),
                "leaves_outside_pct": 100.0 * plan.sizes[plan.outside].sum() / max(plan.n_leaves, 1),
                "leaves_found_pct": 100.0 * plan.sizes[self.leaf_found].sum() / max(plan.n_leaves, 1)}

    def paint(self, model: mujoco.MjModel) -> None:
        if self.geoms is None:
            self.geoms = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fruit{i}")
                                   for i in range(len(self.outside))])
            self.leaf_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"leaves{k}")
                               for k in range(len(self.plan.groups))]
        model.geom_rgba[self.geoms, :3] = self.colours["hidden"]
        model.geom_rgba[self.geoms[self.outside], :3] = self.colours["outside"]
        model.geom_rgba[self.geoms[self.found], :3] = self.colours["found"]
        for k in range(len(self.plan.groups)):
            state = "outside" if self.plan.outside[k] else "found" if self.leaf_found[k] else "hidden"
            model.geom_rgba[self.leaf_geoms[k], :3] = self.leaf_colours[state]

    def update(self, model: mujoco.MjModel, data: mujoco.MjData, stops: list[dict]) -> None:
        """Take the photograph of every stop reached since the last call."""
        fresh, self.n_stops = [s for s in stops[self.n_stops:] if s["reached"]], len(stops)
        for stop in fresh:
            self.n_photos += 1
            lit = np.array([stop["point"] in pts for pts in self.plan.points]) & ~self.leaf_found
            self.leaf_found |= lit
            self.last_new_leaves = int(self.plan.sizes[lit].sum())
            position = data.body("camera").xpos.copy()
            self.last_camera = Camera.look_at(position, position + [0.0, 0.0, 1.0],
                                              up=np.array([1.0, 0.0, 0.0]), **INTRINSICS)
            from_tree = Camera.look_at(position - self.lift, position - self.lift + [0.0, 0.0, 1.0],
                                       up=np.array([1.0, 0.0, 0.0]), **INTRINSICS)
            new = visible_fruits(self.scene, from_tree) & ~self.outside & ~self.found
            self.found |= new
            self.last_new, self.last_time = int(new.sum()), data.time
        self.paint(model)

    def overlay(self, draw, scene: mujoco.MjvScene, size: tuple[int, int], min_radius: float = 5.0) -> None:
        """Draw every fruit on a rendered frame of ``scene``: found, to find, or seen from outside."""
        eyes = scene.camera
        position = (np.array(eyes[0].pos) + np.array(eyes[1].pos)) / 2
        forward = (np.array(eyes[0].forward) + np.array(eyes[1].forward)) / 2
        up = (np.array(eyes[0].up) + np.array(eyes[1].up)) / 2
        focal = size[1] / 2 * eyes[0].frustum_near / eyes[0].frustum_top
        xy, depth = project(self.tree.fruit_centres + self.lift, position, forward, up, focal, size)
        found = tuple(int(255 * c) for c in self.colours["found"])
        grey = tuple(int(255 * c) for c in self.colours["outside"])
        for i in np.argsort(-depth):  # far ones first
            if depth[i] <= 0:
                continue
            x, y = xy[i]
            r = max(min_radius, focal * self.tree.fruit_radius / depth[i])
            if self.found[i]:
                draw.ellipse([x - r, y - r, x + r, y + r], fill=found)
            elif self.outside[i]:
                draw.ellipse([x - r / 2, y - r / 2, x + r / 2, y + r / 2], fill=grey)
            else:
                draw.ellipse([x - r, y - r, x + r, y + r], outline=found, width=2)

    def flashing(self, data: mujoco.MjData) -> bool:
        return data.time - self.last_time < self.flash_time

    def draw(self, scene: mujoco.MjvScene, data: mujoco.MjData, rgb=(1.0, 1.0, 1.0)) -> None:
        """While a photograph is fresh, draw the edges of what the camera took in."""
        if not self.flashing(data):
            return
        cam = self.last_camera
        right, down, forward = cam.rotation
        tx = np.tan(np.radians(cam.hfov_deg) / 2)
        ty = tx * cam.height / cam.width
        corners = [cam.position + self.reach * (forward + sx * tx * right + sy * ty * down)
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        segments = [(cam.position, c) for c in corners]
        segments += [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        colour = np.array([*rgb, 1.0], dtype=np.float32)
        for a, b in segments:
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                                np.eye(3).ravel(), colour)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 3.0, np.asarray(a, dtype=float),
                                 np.asarray(b, dtype=float))
            scene.ngeom += 1
