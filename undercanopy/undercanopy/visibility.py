"""Geometric visibility of fruit from a camera, by ray casting.

A fruit is visible from a camera when all three hold:

1. its centre projects inside the image (in front of the camera, inside the FOV);
2. its projected diameter is at least ``min_diameter_px``;
3. at least ``min_visible_frac`` of K sample points on its camera-facing side
   project inside the image and have an unobstructed ray to the camera.

Occluders are the tree mesh (trunk, leaves) and every fruit, including the fruit
being tested: its far side cannot hide its near side, because the sample points
lie on the near side and the fruit is convex.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import open3d as o3d

from .camera import Camera
from .tree import Tree, uv_sphere_mesh


@dataclass(frozen=True)
class VisibilityParams:
    min_diameter_px: float = 16.0
    min_visible_frac: float = 0.3
    n_samples: int = 32  # K

    def describe(self) -> dict:
        return asdict(self)


class Scene:
    """Ray-casting scene for one tree. Build once, query from many cameras."""

    def __init__(self, tree: Tree):
        self.tree = tree
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(
            o3d.core.Tensor(tree.vertices), o3d.core.Tensor(tree.triangles)
        )
        n = len(tree.fruit_centres)
        if n:
            # Inscribed sphere meshes: the true sphere surface, where the sample
            # points sit, is never behind the fruit's own mesh as seen by the camera.
            sv, st = uv_sphere_mesh()
            verts = (tree.fruit_centres[:, None, :] + tree.fruit_radius * sv[None]).reshape(-1, 3)
            tris = (st[None] + len(sv) * np.arange(n)[:, None, None]).reshape(-1, 3)
            self._scene.add_triangles(
                o3d.core.Tensor(verts.astype(np.float32)),
                o3d.core.Tensor(tris.astype(np.uint32)),
            )

    def hit_distance(self, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """Distance along each unit direction from ``origin`` to the first surface; inf if none."""
        rays = np.concatenate([np.broadcast_to(origin, dirs.shape), dirs], axis=1)
        return self._scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()

    def free_rays(self, origin: np.ndarray, targets: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        """True where the segment origin -> target hits nothing before the target."""
        delta = targets - origin
        dist = np.linalg.norm(delta, axis=1)
        dirs = delta / dist[:, None]
        rays = np.concatenate([np.broadcast_to(origin, dirs.shape), dirs], axis=1)
        t_hit = self._scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        return t_hit >= dist - eps


def _facing_samples(centres: np.ndarray, radius: float, cam_pos: np.ndarray, k: int) -> np.ndarray:
    """K points on the camera-facing side of each sphere, uniform over its silhouette.

    A sunflower pattern on the disc seen by the camera is lifted onto the sphere,
    so each point stands for an equal share of the fruit's *image* area. That is
    the quantity a detector cares about. Deterministic: no random numbers.

    centres is (N, 3); the result is (N, K, 3).
    """
    to_cam = cam_pos - centres
    d = np.linalg.norm(to_cam, axis=1, keepdims=True)
    w = to_cam / d
    helper = np.where(np.abs(w[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    u = np.cross(w, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(w, u)
    # From distance d only the cap with cos(angle) > r/d is seen; stay just inside it.
    rho_max = 0.98 * np.sqrt(np.maximum(0.0, 1 - (radius / d) ** 2))  # (N, 1)
    i = np.arange(k)
    rho = rho_max * np.sqrt((i + 0.5) / k)  # (N, K)
    phi = i * np.pi * (3 - np.sqrt(5))
    local = (
        (rho * np.cos(phi))[:, :, None] * u[:, None, :]
        + (rho * np.sin(phi))[:, :, None] * v[:, None, :]
        + np.sqrt(1 - rho**2)[:, :, None] * w[:, None, :]
    )
    return centres[:, None, :] + radius * local


def visible_fraction(scene: Scene, camera: Camera, params: VisibilityParams) -> np.ndarray:
    """Per-fruit fraction of sample points seen by the camera, in [0, 1].

    Fruits failing the FOV or pixel-size test get 0 without casting rays.
    """
    tree = scene.tree
    centres = tree.fruit_centres
    n = len(centres)
    frac = np.zeros(n)
    if n == 0:
        return frac
    _, depth = camera.project(centres)
    in_fov = camera.in_image(centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        diameter_px = np.where(depth > 0, 2 * tree.fruit_radius * camera.focal_px / depth, 0.0)
    # A camera inside a fruit sees nothing useful of it.
    outside = np.linalg.norm(centres - camera.position, axis=1) > tree.fruit_radius
    candidates = np.flatnonzero(in_fov & (diameter_px >= params.min_diameter_px) & outside)
    if len(candidates) == 0:
        return frac
    k = params.n_samples
    points = _facing_samples(centres[candidates], tree.fruit_radius, camera.position, k)
    points = points.reshape(-1, 3)
    ok = camera.in_image(points) & scene.free_rays(camera.position, points)
    frac[candidates] = ok.reshape(len(candidates), k).mean(axis=1)
    return frac


def visible_fruits(scene: Scene, camera: Camera, params: VisibilityParams | None = None) -> np.ndarray:
    """Boolean mask over the tree's fruits: visible from this camera or not."""
    params = params or VisibilityParams()
    return visible_fraction(scene, camera, params) >= params.min_visible_frac


def visible_from_any(scene: Scene, cameras, params: VisibilityParams | None = None) -> np.ndarray:
    """Boolean mask over fruits: visible from at least one of the cameras."""
    mask = np.zeros(len(scene.tree.fruit_centres), dtype=bool)
    for camera in cameras:
        mask |= visible_fruits(scene, camera, params)
    return mask


def gap_fraction(scene: Scene, camera: Camera, grid: tuple[int, int] = (96, 54)) -> float:
    """Share of the image in which the camera sees sky: rays that hit nothing.

    The image is sampled on a regular ``grid`` (columns, rows) of pixel centres.
    Everything in the scene counts as not-sky: leaves, branches, trunk, fruit.
    This is the simulated counterpart of thresholding a real upward photo into
    sky and canopy, and is what the leaf density gets calibrated against.
    """
    dirs = camera.pixel_rays(*grid)
    rays = np.concatenate([np.broadcast_to(camera.position, dirs.shape), dirs], axis=1)
    t_hit = scene._scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
    return float(np.isinf(t_hit).mean())
