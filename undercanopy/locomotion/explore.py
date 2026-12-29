"""A robot that decides where to photograph next from what it has seen so far.

The robot keeps a map of the ground plan in square cells. Each cell is
unknown, open sky, or under the tree. Every photograph looks up through a grid
of rays: a ray that meets the tree marks the cell under the place it met it,
and a ray that meets nothing marks the cell it passes over at a set height as
sky. A cell under the tree with an unknown cell beside it is on the edge of
what the robot knows. The robot goes to stand under the nearest such cell
(optionally weighing in how much unknown ground lies around it) and
photographs again, and stops only when no edge is left: the tree's outline is
then closed all the way round and everything inside it has been looked at.

This is frontier exploration, a fixed rule; nothing is learnt. The robot does
know where the trunk is, which it uses only if its first photograph shows no
tree at all. Telling tree from sky in a photograph is taken as perfect: it is
done by ray casting against the true tree.

Every photograph also gets a value between 0 and 1, worked out before it is
taken and only from the map: the share of the picture's footprint that is
known to be under the tree, where a cell counts half for each earlier
photograph whose footprint already covered it. Unknown ground counts nothing.
The simulator has no disease in it; the value stands for how much new leaf
underside a photograph should bring, which is where a disease would be looked
for. ``photos.leaves_added`` gives what each photograph did bring, to check
the value against. With ``choose="value"`` the robot goes where a photograph
is worth most for the distance, and turns to the open edges only when no
photograph is worth ``stop_value``. Counting unknown cells, or how steeply each cell had been
seen, was tried first and did not follow the leaves actually added.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from undercanopy.tree import Tree
from undercanopy.visibility import Scene

UNKNOWN, SKY, CANOPY = 0, 1, 2


@dataclass(frozen=True)
class ExploreParams:
    cell: float = 0.2  # map cell [m]
    half_extent: float = 3.2  # the map covers a square this far from the trunk [m]
    rays: tuple[int, int] = (64, 36)  # rays per photograph, across and down the image
    hfov_deg: float = 66.0
    aspect: float = 16 / 9
    sky_height: float = 1.5  # a ray that meets nothing is recorded where it passes this height [m]
    max_photos: int = 40
    gain_window: int = 0  # unknown cells are counted this many cells around an edge; 0: nearest edge wins
    travel_weight: float = 0.5  # [m]; larger makes distance matter less against unknown ground
    first_step: float = 0.6  # with no tree seen yet, move this far towards the trunk [m]
    foliage_rise: float = 1.2  # height of the foliage above the camera taken for a photo's value [m]
    repeat_worth: float = 0.5  # what a cell is worth each further time a photograph covers it
    min_value: float = 0.0  # an edge whose photograph is worth less than this is left alone
    choose: str = "nearest"  # "nearest": the nearest open edge; "value": the most valuable photograph
    stop_value: float = 0.3  # choosing by value, with no photograph worth this much go back to edges
    value_travel: float = 0.5  # choosing by value, divide by (1 + this * distance [m])
    give_up_after: float = 6.0  # drop a goal after this long without getting 5 cm nearer [s]

    def describe(self) -> dict:
        return asdict(self)


class Explorer:
    def __init__(self, tree: Tree, params: ExploreParams | None = None):
        self.params = p = params or ExploreParams()
        self.scene = Scene(tree)
        self.n = int(round(2 * p.half_extent / p.cell))
        self.map = np.zeros((self.n, self.n), dtype=np.uint8)
        self.dead = np.zeros((self.n, self.n), dtype=bool)  # edges given up on
        self.covered = np.zeros((self.n, self.n), dtype=int)  # photographs that took in each cell
        self.n_photos, self.target, self.grid, self.clearance = 0, None, None, 0.0
        self.next_value, self.last_value = None, None
        ij = np.indices((self.n, self.n)).transpose(1, 2, 0)
        self.centres = (ij + 0.5) * p.cell - p.half_extent
        tx = np.tan(np.radians(p.hfov_deg) / 2)
        u, v = np.meshgrid(np.linspace(-tx, tx, p.rays[0]),
                           np.linspace(-tx / p.aspect, tx / p.aspect, p.rays[1]))
        # MuJoCo cameras look along their -z axis.
        self.image_rays = np.column_stack([u.ravel(), v.ravel(), -np.ones(u.size)])

    def bind(self, grid, clearance: float) -> None:
        """Give the explorer the planner's obstacle grid (or None) and the trunk clearance."""
        self.grid, self.clearance = grid, clearance

    def cell_of(self, xy: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(xy) + self.params.half_extent) / self.params.cell).astype(int)

    def xy_of(self, cell) -> np.ndarray:
        return (np.asarray(cell) + 0.5) * self.params.cell - self.params.half_extent

    def frontier(self) -> np.ndarray:
        """(K, 2) cells under the tree that touch an unknown cell."""
        unknown = np.pad(self.map == UNKNOWN, 1, constant_values=False)
        beside = unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
        return np.argwhere((self.map == CANOPY) & beside & ~self.dead)

    def footprint(self, xy: np.ndarray) -> np.ndarray:
        """Cells a photograph from ``xy`` takes in at the height of the foliage."""
        p = self.params
        # A disc of the same area as the picture's rectangle: the heading is not known yet.
        tx = np.tan(np.radians(p.hfov_deg) / 2)
        radius = p.foliage_rise * np.sqrt(4 * tx * tx / p.aspect / np.pi)
        return np.linalg.norm(self.centres - np.asarray(xy, dtype=float), axis=2) <= radius

    def value(self, xy: np.ndarray) -> float:
        """Share of a photograph from ``xy`` expected to show foliage not photographed before."""
        worth = (self.map == CANOPY) * self.params.repeat_worth ** self.covered
        return float(worth[self.footprint(xy)].mean())

    def _stand(self, xy: np.ndarray) -> np.ndarray | None:
        """Where the robot can stand to be under ``xy``, or None."""
        if self.grid is not None:
            free = self.grid.nearest_free(tuple(self.grid.cell_of(xy)), reach=6)
            return None if free is None else self.grid.xy_of(free)
        r = float(np.linalg.norm(xy))
        return xy if r >= self.clearance else xy * self.clearance / max(r, 1e-9)

    def next_goal(self, xy: np.ndarray) -> np.ndarray | None:
        p = self.params
        if self.n_photos == 0:
            return np.array(xy, dtype=float)  # the first photograph is taken where it stands
        if self.n_photos >= p.max_photos:
            return None
        if p.choose == "value" and (goal := self._most_valuable(xy)) is not None:
            return goal
        cells = self.frontier()
        if len(cells) == 0:
            if (self.map == CANOPY).any() or self.n_photos > 5:
                return None  # the outline is closed
            self.target = self.next_value = None
            return self._stand(xy - p.first_step * xy / max(np.linalg.norm(xy), 1e-9))
        centres = self.xy_of(cells)
        # Prefer an edge with much unknown ground around it, and a near one to a far one.
        w = p.gain_window
        unknown = np.pad(self.map == UNKNOWN, w, constant_values=False)
        gain = np.array([unknown[i:i + 2 * w + 1, j:j + 2 * w + 1].sum() for i, j in cells])
        score = (1 + gain) / (p.travel_weight + np.linalg.norm(centres - xy, axis=1))
        for k in np.argsort(-score):
            goal = self._stand(centres[k])
            worth = None if goal is None else self.value(goal)
            if goal is not None and worth >= p.min_value:
                self.target, self.next_value = tuple(cells[k]), worth
                return goal
            self.dead[tuple(cells[k])] = True
        return None

    def _most_valuable(self, xy: np.ndarray) -> np.ndarray | None:
        """Stand under the cell of known tree whose photograph is worth most for the distance.

        None when no photograph is worth ``stop_value``.
        """
        p = self.params
        cells = np.argwhere((self.map == CANOPY) & ~self.dead)
        goals = [self._stand(c) for c in self.xy_of(cells)]
        keep = [k for k, g in enumerate(goals) if g is not None]
        if not keep:
            return None
        worth = np.array([self.value(goals[k]) for k in keep])
        far = np.array([np.linalg.norm(goals[k] - xy) for k in keep])
        best = int(np.argmax(worth / (1 + p.value_travel * far)))
        if worth.max() < p.stop_value:
            return None
        self.target, self.next_value = tuple(cells[keep[best]]), float(worth[best])
        return goals[keep[best]]

    def failed(self) -> None:
        """The robot could not get to the last goal."""
        if self.target is not None:
            self.dead[self.target] = True

    def photo(self, model: mujoco.MjModel, data: mujoco.MjData) -> int:
        """Take a photograph from the robot's camera as it is now. Returns the cells newly known."""
        p = self.params
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "up")
        origin = data.cam_xpos[cam].copy()
        dirs = self.image_rays @ data.cam_xmat[cam].reshape(3, 3).T
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        t_hit = self.scene.hit_distance(origin, dirs)
        hit = np.isfinite(t_hit)
        self.last_value = self.value(origin[:2])
        known_before = int((self.map != UNKNOWN).sum())
        up = ~hit & (dirs[:, 2] > 1e-3)
        sky_points = origin + dirs[up] * ((p.sky_height - origin[2]) / dirs[up, 2])[:, None]
        for points, value in ((sky_points, SKY), (origin + dirs[hit] * t_hit[hit, None], CANOPY)):
            cells = self.cell_of(points[:, :2])
            inside = np.all((cells >= 0) & (cells < self.n), axis=1)
            i, j = cells[inside].T
            if value == SKY:
                keep = self.map[i, j] == UNKNOWN  # tree seen over a cell outranks sky
                i, j = i[keep], j[keep]
            self.map[i, j] = value
        self.covered += self.footprint(origin[:2])
        new = int((self.map != UNKNOWN).sum()) - known_before
        if self.target is not None and (new == 0 or len(self.frontier()) and
                                        tuple(self.target) in map(tuple, self.frontier())):
            self.dead[self.target] = True  # standing under it did not open it up
        self.n_photos += 1
        return new

    def summary(self) -> dict:
        return {"photos": self.n_photos, "cells_under_tree": int((self.map == CANOPY).sum()),
                "cells_sky": int((self.map == SKY).sum()), "edges_left": int(len(self.frontier())),
                "edges_given_up": int(self.dead.sum()), "params": self.params.describe()}

    def draw(self, scene: mujoco.MjvScene, ground_height, rgb_tree=(0.9, 0.9, 0.9),
             rgb_edge=(1.0, 0.84, 0.0)) -> None:
        """Draw the map on the ground: cells under the tree, and the edges still open."""
        edge = np.zeros_like(self.dead)
        f = self.frontier()
        edge[f[:, 0], f[:, 1]] = True
        half = self.params.cell / 2 * 0.8
        for i, j in np.argwhere(self.map == CANOPY):
            if scene.ngeom >= scene.maxgeom:
                return
            x, y = self.xy_of((i, j))
            z = float(ground_height(x, y)) + 0.02 if ground_height is not None else 0.02
            rgb = rgb_edge if edge[i, j] else rgb_tree
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                                np.array([half, half, 0.002]), np.array([x, y, z]),
                                np.eye(3).ravel(), np.array([*rgb, 1.0], dtype=np.float32))
            scene.ngeom += 1
