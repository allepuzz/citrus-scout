"""Path planning on the orchard ground: A* on a grid, with the true map.

The trunk and the stones are obstacles to go around. Everything else (rough
soil, rings, beds, furrows, hoses, sticks, loose fruit) is free space that the
robot has to cross. Both robots use the same clearance around stones; the
clearance around the trunk follows the robot's width, since nothing passes
over a trunk.
"""

from __future__ import annotations

import heapq
from dataclasses import asdict, dataclass

import numpy as np

from .models import Terrain


@dataclass(frozen=True)
class PlannerParams:
    cell: float = 0.05  # grid pitch [m]
    stone_clearance: float = 0.25  # kept between the path and a stone's edge [m]
    margin: float = 0.05  # extra clearance around every obstacle [m]

    def describe(self) -> dict:
        return asdict(self)


class GridMap:
    """Blocked cells of one terrain for one robot."""

    def __init__(self, terrain: Terrain, robot, params: PlannerParams | None = None):
        self.params = params = params or PlannerParams()
        p = terrain.params
        self.extent = e = p.half_extent - 0.3  # stay off the edge of the ground
        self.n = n = int(round(2 * e / params.cell)) + 1
        ticks = np.linspace(-e, e, n)
        xx, yy = np.meshgrid(ticks, ticks, indexing="ij")
        blocked = np.hypot(xx, yy) < p.trunk_radius + robot.half_width + params.margin
        for x, y, a, b, *_ in terrain.stones:
            blocked |= np.hypot(xx - x, yy - y) < max(a, b) + params.stone_clearance + params.margin
        self.blocked = blocked

    def cell_of(self, xy) -> tuple[int, int]:
        ij = np.round((np.asarray(xy, dtype=float) + self.extent) / self.params.cell).astype(int)
        return tuple(int(v) for v in np.clip(ij, 0, self.n - 1))

    def xy_of(self, cell) -> np.ndarray:
        return np.asarray(cell, dtype=float) * self.params.cell - self.extent

    def free_line(self, a: np.ndarray, b: np.ndarray) -> bool:
        steps = max(2, int(np.linalg.norm(b - a) / (self.params.cell / 2)) + 1)
        for t in np.linspace(0, 1, steps):
            if self.blocked[self.cell_of(a + t * (b - a))]:
                return False
        return True

    def nearest_free(self, cell: tuple[int, int], reach: int = 12) -> tuple[int, int] | None:
        """Closest free cell, for a robot that was pushed into a clearance zone."""
        if not self.blocked[cell]:
            return cell
        best, best_d = None, np.inf
        for i in range(max(0, cell[0] - reach), min(self.n, cell[0] + reach + 1)):
            for j in range(max(0, cell[1] - reach), min(self.n, cell[1] + reach + 1)):
                d = (i - cell[0]) ** 2 + (j - cell[1]) ** 2
                if not self.blocked[i, j] and d < best_d:
                    best, best_d = (i, j), d
        return best

    def astar(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 2**0.5), (1, -1, 2**0.5), (-1, 1, 2**0.5), (-1, -1, 2**0.5)]
        h = lambda c: ((c[0] - goal[0]) ** 2 + (c[1] - goal[1]) ** 2) ** 0.5  # noqa: E731
        best = {start: 0.0}
        parent: dict = {}
        heap = [(h(start), 0.0, start)]
        while heap:
            _, g, cell = heapq.heappop(heap)
            if cell == goal:
                path = [cell]
                while path[-1] in parent:
                    path.append(parent[path[-1]])
                return path[::-1]
            if g > best.get(cell, np.inf):
                continue
            for di, dj, cost in moves:
                nxt = (cell[0] + di, cell[1] + dj)
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or self.blocked[nxt]:
                    continue
                ng = g + cost
                if ng < best.get(nxt, np.inf):
                    best[nxt], parent[nxt] = ng, cell
                    heapq.heappush(heap, (ng + h(nxt), ng, nxt))
        return None

    def plan(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> list[np.ndarray] | None:
        """Waypoints from start to goal, the goal last. None if the goal cannot be reached."""
        goal = self.cell_of(goal_xy)
        start = self.nearest_free(self.cell_of(start_xy))
        if self.blocked[goal] or start is None:
            return None
        cells = self.astar(start, goal)
        if cells is None:
            return None
        pts = [self.xy_of(c) for c in cells]
        pts[-1] = np.asarray(goal_xy, dtype=float)
        # Keep only the corners: from each kept point, jump to the farthest visible one.
        out, i = [], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.free_line(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out or [pts[-1]]
