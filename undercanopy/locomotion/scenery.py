"""Things to look at in a rendered run: the tree crown and the photo points.

None of it collides with anything, so a run with scenery gives the same
numbers as a run without. The trunk is already part of the terrain.
"""

from __future__ import annotations

import numpy as np

from undercanopy.tree import Tree

LEAF_RGBS = ("0.10 0.30 0.09", "0.16 0.45 0.14", "0.26 0.58 0.20")  # three shades, mixed at random
NO_CONTACT = 'contype="0" conaffinity="0"'


def _numbers(array: np.ndarray, fmt: str) -> str:
    return " ".join(format(x, fmt) for x in np.asarray(array).ravel())


def tree_scenery(tree: Tree, points: np.ndarray, ground_height=None,
                 leaf_groups: list[np.ndarray] | None = None) -> tuple[str, str]:
    """(asset xml, worldbody xml): leaves in three shades, branches, fruit, photo markers.

    Leaf quads are written with both windings so they show from above and below.
    ``ground_height(x, y)`` places the photo markers on uneven ground and lifts
    the tree to the ground at its trunk, where the terrain's trunk stands.
    ``leaf_groups`` splits the leaves into those sets of indices, one mesh each
    (``leaves0``, ``leaves1``, ...), so that each set can be recoloured later.
    """
    p = tree.params
    n = len(tree.leaf_centres)
    asset, world = "", ""
    if n:
        # The leaf quads are the last 4 n vertices of the occluder mesh.
        verts = tree.vertices[-4 * n:] if not p.opaque_shell else None
        if verts is None:
            raise ValueError("scenery needs a tree without the debug shell")
        shade = np.random.default_rng(tree.seed).integers(len(LEAF_RGBS), size=n)
        if leaf_groups is None:
            leaf_groups = [np.flatnonzero(shade == k) for k in range(len(LEAF_RGBS))]
        for k, idx in enumerate(leaf_groups):
            rgb = LEAF_RGBS[k % len(LEAF_RGBS)]
            if len(idx) == 0:
                continue
            base = 4 * np.arange(len(idx))[:, None]
            front = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
            faces = np.concatenate([front, front[:, ::-1]])
            quad = verts.reshape(n, 4, 3)[idx]
            asset += (f'<mesh name="leaves{k}" inertia="shell" vertex="{_numbers(quad, ".4f")}" '
                      f'face="{_numbers(faces, "d")}"/>')
            world += (f'<geom name="leaves{k}" type="mesh" mesh="leaves{k}" {NO_CONTACT} '
                      f'rgba="{rgb} 1"/>')
    for b in tree.branches:
        world += (f'<geom type="capsule" fromto="{_numbers(b[:6], ".4f")}" size="{(b[6] + b[7]) / 2:.4f}" '
                  f'{NO_CONTACT} rgba="0.4 0.26 0.13 1"/>')
    for i, c in enumerate(tree.fruit_centres):
        world += (f'<geom name="fruit{i}" type="sphere" pos="{_numbers(c, ".4f")}" size="{p.fruit_radius}" '
                  f'{NO_CONTACT} rgba="0.95 0.85 0.1 1"/>')
    lift = float(ground_height(0.0, 0.0)) if ground_height is not None else 0.0
    world = f'<body name="tree" pos="0 0 {lift:.4f}">{world}</body>'
    for i, (x, y) in enumerate(points):
        z = float(ground_height(x, y)) if ground_height is not None else 0.0
        world += (f'<geom name="photo{i}" type="cylinder" pos="{x:.3f} {y:.3f} {z + 0.003:.4f}" '
                  f'size="0.07 0.003" {NO_CONTACT} rgba="0.85 0.1 0.1 1"/>')
    return asset, world
