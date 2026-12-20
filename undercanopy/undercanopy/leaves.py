"""Geometric observation of leaves: which side a camera sees, and how sharply.

Each leaf is a flat square with two sides. The upper side is the one whose
normal has a positive z component; the underside is the other one.

A camera observes one side of a leaf when at least ``min_visible_frac`` of an
``n_side`` x ``n_side`` grid of points on the leaf project inside the image with
a free ray to the camera. The resolution of that observation is the image
sampling on the leaf along its most foreshortened direction,

    focal_px / depth * |cos(incidence)|      [pixels per millimetre]

so a leaf seen edge-on scores close to zero however near the camera is.

This says whether a leaf is seen and at what resolution. It does not say whether
a symptom on it would be detected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .camera import Camera
from .tree import Tree
from .visibility import Scene

UPPER, LOWER = 0, 1


@dataclass(frozen=True)
class LeafParams:
    n_side: int = 3  # sample points per leaf edge
    min_visible_frac: float = 0.5

    def describe(self) -> dict:
        return asdict(self)


def leaf_samples(tree: Tree, n_side: int, index: np.ndarray | None = None) -> np.ndarray:
    """Grid of points on each leaf, cell-centred. Result is (L, n_side**2, 3)."""
    index = np.arange(len(tree.leaf_centres)) if index is None else index
    t = ((np.arange(n_side) + 0.5) / n_side - 0.5) * tree.params.leaf_size
    a, b = (x.ravel() for x in np.meshgrid(t, t))
    u, v = tree.leaf_axes[index, 0], tree.leaf_axes[index, 1]
    return (
        tree.leaf_centres[index, None, :]
        + a[None, :, None] * u[:, None, :]
        + b[None, :, None] * v[:, None, :]
    )


def observe_leaves(scene: Scene, camera: Camera, params: LeafParams | None = None,
                   floor: float = 0.0) -> np.ndarray:
    """Resolution at which the camera sees each leaf side, in px/mm.

    Result is (2, L): row ``UPPER`` and row ``LOWER``. Zero means not observed.
    A camera sees at most one side of a leaf. Leaves whose resolution would be
    below ``floor`` are skipped without casting rays and reported as zero.
    """
    params = params or LeafParams()
    tree = scene.tree
    centres = tree.leaf_centres
    out = np.zeros((2, len(centres)))
    if len(centres) == 0:
        return out
    to_cam = camera.position - centres
    dist = np.linalg.norm(to_cam, axis=1)
    cos_inc = np.einsum("ij,ij->i", tree.leaf_upper_normals, to_cam) / np.maximum(dist, 1e-12)
    _, depth = camera.project(centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(depth > 0, camera.focal_px / depth / 1000.0 * np.abs(cos_inc), 0.0)
    candidates = np.flatnonzero(camera.in_image(centres) & (res > 0) & (res >= floor))
    if len(candidates) == 0:
        return out
    k = params.n_side**2
    points = leaf_samples(tree, params.n_side, candidates).reshape(-1, 3)
    # The ray ends on the leaf itself, so allow for that hit; 1 mm of slack.
    ok = camera.in_image(points) & scene.free_rays(camera.position, points, eps=1e-3)
    seen = ok.reshape(len(candidates), k).mean(axis=1) >= params.min_visible_frac
    idx = candidates[seen]
    side = np.where(cos_inc[idx] > 0, UPPER, LOWER)
    out[side, idx] = res[idx]
    return out


def best_resolution(scene: Scene, cameras, params: LeafParams | None = None,
                    floor: float = 0.0) -> np.ndarray:
    """Best resolution of each leaf side over a set of cameras. Shape (2, L)."""
    best = np.zeros((2, len(scene.tree.leaf_centres)))
    for camera in cameras:
        np.maximum(best, observe_leaves(scene, camera, params, floor), out=best)
    return best


def coverage(tree: Tree, best: np.ndarray, threshold: float) -> dict:
    """Share of leaf sides seen at ``threshold`` px/mm or better.

    Keys: upper, lower (all leaves), the same split into interior and shell
    leaves, and ``either`` (leaves with at least one side seen). None when the
    group is empty.
    """
    seen = best >= threshold
    interior = tree.leaf_is_interior

    def share(mask: np.ndarray, group: np.ndarray):
        return float(mask[group].mean()) if group.any() else None

    everything = np.ones(len(interior), dtype=bool)
    out = {"either": share(seen.any(axis=0), everything)}
    for name, row in (("upper", UPPER), ("lower", LOWER)):
        out[name] = share(seen[row], everything)
        out[f"{name}_interior"] = share(seen[row], interior)
        out[f"{name}_shell"] = share(seen[row], ~interior)
    return out
