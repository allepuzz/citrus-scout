"""Procedural tree: trunk, scaffold branches, ellipsoidal crown of leaf quads, fruit.

Everything is parameterised and seeded. Units are metres. The ground is z = 0 and
the trunk axis is the z axis.

Positions inside the crown are described by a normalised radius ``s`` in [0, 1]:
the crown surface shrunk by a factor ``s`` about the crown origin passes through
the point, so ``s = 1`` is the crown surface. The "outer shell" is
``s >= shell_inner``; the "interior" is the rest.

Two crown shapes:

* ``ellipsoid``: a full ellipsoid between the skirt and the tree top; the origin
  is its centre, so the shell wraps the crown all round, underside included.
* ``dome``: a flat base at skirt height under the surface
  ``z = H * (1 - r^2/R^2)^k``. ``k = 0.5`` is half an ellipsoid, ``k = 1`` a
  paraboloid. The origin is the centre of the base, so the shell covers the top
  and the sides and the base is open to the interior.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class TreeParams:
    # Geometry
    trunk_height: float = 0.5  # ground to crown skirt [m]
    trunk_radius: float = 0.08  # [m]
    crown_radius: float = 1.8  # horizontal semi-axis of the crown [m]
    tree_height: float = 3.5  # ground to top of crown [m]
    crown_shape: str = "ellipsoid"  # "ellipsoid" or "dome"
    crown_exponent: float = 0.5  # dome only: k in z = H (1 - r^2/R^2)^k, 0 < k <= 1
    # Branches: straight tapered limbs. Main branches leave the trunk top towards
    # the shell; each carries n_sub_branches secondary limbs.
    n_main_branches: int = 4
    n_sub_branches: int = 3
    branch_radius: float = 0.035  # main branch radius at the trunk [m]
    # Where the outer shell starts, as normalised radius. Shared by leaves and fruit.
    shell_inner: float = 0.7
    # Leaves
    leaf_size: float = 0.08  # side of the square leaf quad [m]
    leaf_area_density: float = 1.0  # one-sided leaf area per crown volume [m^2/m^3]
    leaf_shell_frac: float = 0.5  # share of leaves forced into the outer shell;
    # the rest are uniform over the whole crown volume
    # Fruit
    n_fruits: int = 150
    fruit_radius: float = 0.03  # [m]
    fruit_interior_frac: float = 0.5  # share of fruit with s < shell_inner
    # Debug: wrap the crown in a closed opaque ellipsoid (used by the tests)
    opaque_shell: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.trunk_height < self.tree_height:
            raise ValueError("need 0 < trunk_height < tree_height")
        if self.crown_shape not in ("ellipsoid", "dome"):
            raise ValueError("crown_shape must be 'ellipsoid' or 'dome'")
        if not 0 < self.crown_exponent <= 1:
            raise ValueError("crown_exponent must be in (0, 1]")
        if not 0 < self.shell_inner < 1:
            raise ValueError("shell_inner must be in (0, 1)")
        for name in ("leaf_shell_frac", "fruit_interior_frac"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.leaf_area_density < 0 or self.n_fruits < 0:
            raise ValueError("leaf_area_density and n_fruits must be >= 0")
        if self.n_main_branches < 0 or self.n_sub_branches < 0:
            raise ValueError("branch counts must be >= 0")

    @property
    def crown_semi_axes(self) -> np.ndarray:
        half_height = (self.tree_height - self.trunk_height) / 2
        return np.array([self.crown_radius, self.crown_radius, half_height])

    @property
    def crown_centre(self) -> np.ndarray:
        return np.array([0.0, 0.0, (self.tree_height + self.trunk_height) / 2])

    @property
    def crown_origin(self) -> np.ndarray:
        """Point about which the crown surface is shrunk to define ``s``."""
        if self.crown_shape == "dome":
            return np.array([0.0, 0.0, self.trunk_height])
        return self.crown_centre

    @property
    def crown_scale(self) -> np.ndarray:
        """Lengths that map the crown to its unit shape, measured from the origin."""
        if self.crown_shape == "dome":
            return np.array(
                [self.crown_radius, self.crown_radius, self.tree_height - self.trunk_height]
            )
        return self.crown_semi_axes

    @property
    def crown_volume(self) -> float:
        if self.crown_shape == "dome":
            r, _, h = self.crown_scale
            return float(np.pi * r**2 * h / (self.crown_exponent + 1))
        return float(4 / 3 * np.pi * np.prod(self.crown_semi_axes))

    def crown_s(self, points: np.ndarray) -> np.ndarray:
        """Normalised radius of world points."""
        q = (np.asarray(points, dtype=float) - self.crown_origin) / self.crown_scale
        if self.crown_shape == "dome":
            return _dome_s(np.hypot(q[:, 0], q[:, 1]), np.maximum(q[:, 2], 0.0), self.crown_exponent)
        return np.linalg.norm(q, axis=1)

    @property
    def n_leaves(self) -> int:
        return int(round(self.leaf_area_density * self.crown_volume / self.leaf_size**2))


@dataclass(frozen=True)
class Tree:
    params: TreeParams
    seed: int
    vertices: np.ndarray  # (V, 3) float32, occluder mesh (trunk + leaves [+ shell])
    triangles: np.ndarray  # (T, 3) uint32
    leaf_centres: np.ndarray  # (L, 3), kept for plotting
    branches: np.ndarray  # (B, 8): start xyz, end xyz, start radius, end radius
    fruit_centres: np.ndarray  # (F, 3)
    fruit_s: np.ndarray  # (F,) normalised radius of each fruit
    leaf_axes: np.ndarray  # (L, 3, 3): in-plane u, in-plane v, normal of each leaf

    @property
    def fruit_radius(self) -> float:
        return self.params.fruit_radius

    @property
    def fruit_is_interior(self) -> np.ndarray:
        return self.fruit_s < self.params.shell_inner

    @property
    def leaf_upper_normals(self) -> np.ndarray:
        """Normal of the upper side of each leaf: the one with a positive z component."""
        n = self.leaf_axes[:, 2]
        return np.where(n[:, 2:3] < 0, -n, n)

    @property
    def leaf_s(self) -> np.ndarray:
        """Normalised crown radius of each leaf centre."""
        return self.params.crown_s(self.leaf_centres)

    @property
    def leaf_is_interior(self) -> np.ndarray:
        return self.leaf_s < self.params.shell_inner

    def describe(self) -> dict:
        return {"seed": self.seed, **asdict(self.params)}


# --------------------------------------------------------------------------- sampling


def _unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _sample_s(rng: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
    """Normalised radii uniform *in volume* between lo and hi."""
    u = rng.uniform(size=n)
    return np.cbrt(lo**3 + u * (hi**3 - lo**3))


def _dome_s(r: np.ndarray, h: np.ndarray, k: float) -> np.ndarray:
    """Normalised radius in the unit dome ``h <= (1 - r^2)^k``.

    Solves ``h = s * (1 - r^2/s^2)^k`` for ``s`` by bisection. The left side
    grows with ``s``; the root lies between ``max(r, h)`` and ``r + h`` for
    ``k <= 1``.
    """
    lo, hi = np.maximum(r, h), r + h
    for _ in range(50):
        mid = (lo + hi) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(mid > 0, mid * np.maximum(0.0, 1 - (r / mid) ** 2) ** k, 0.0)
        below = val < h
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def _unit_dome_surface(rng: np.random.Generator, n: int, k: float) -> np.ndarray:
    """Points on the unit dome surface such that ``s * point`` is uniform in volume.

    A uniform point of the solid, divided by its own ``s``, lands on the surface
    and is independent of ``s``. Rejection sampling from the bounding box.
    """
    out = np.zeros((0, 3))
    while len(out) < n:
        q = rng.uniform(size=(2 * (n - len(out)) + 16, 3)) * [2, 2, 1] - [1, 1, 0]
        r = np.hypot(q[:, 0], q[:, 1])
        keep = (r < 1) & (q[:, 2] <= (1 - np.minimum(r, 1) ** 2) ** k)
        q, r = q[keep], r[keep]
        s = _dome_s(r, q[:, 2], k)
        ok = s > 1e-3
        out = np.vstack([out, q[ok] / s[ok, None]])
    return out[:n]


def _crown_points(
    rng: np.random.Generator, params: TreeParams, s: np.ndarray
) -> np.ndarray:
    if params.crown_shape == "dome":
        surface = _unit_dome_surface(rng, len(s), params.crown_exponent)
        return params.crown_origin + surface * s[:, None] * params.crown_scale
    # A uniform point of the unit ball mapped through the semi-axes is uniform in
    # the ellipsoid, because the map is affine.
    return params.crown_centre + _unit_vectors(rng, len(s)) * s[:, None] * params.crown_semi_axes


def _crown_point_towards(params: TreeParams, s: float, azimuth: float, latitude: float) -> np.ndarray:
    """Point at normalised radius ``s`` in a direction from the crown origin.

    For the dome the origin is the trunk top, so directions are raised by 20
    degrees and kept between 5 and 85 degrees above the horizontal.
    """
    if params.crown_shape != "dome":
        return params.crown_centre + params.crown_semi_axes * s * _crown_direction(azimuth, latitude)
    elev = np.clip(latitude + np.radians(20), np.radians(5), np.radians(85))
    k = params.crown_exponent
    lo, hi = 0.0, 1 / np.cos(elev)  # distance along the ray, in unit coordinates
    for _ in range(60):
        t = (lo + hi) / 2
        inside = t * np.sin(elev) < max(0.0, 1 - (t * np.cos(elev)) ** 2) ** k
        lo, hi = (t, hi) if inside else (lo, t)
    return params.crown_origin + params.crown_scale * s * lo * _crown_direction(azimuth, elev)


# --------------------------------------------------------------------------- meshes


def cylinder_mesh(radius: float, height: float, segments: int = 24):
    """Closed cylinder along z from 0 to height."""
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
    bottom = np.column_stack([ring, np.zeros(segments)])
    top = np.column_stack([ring, np.full(segments, height)])
    verts = np.vstack([bottom, top, [[0, 0, 0]], [[0, 0, height]]])
    i = np.arange(segments)
    j = (i + 1) % segments
    cb, ct = 2 * segments, 2 * segments + 1
    tris = np.vstack(
        [
            np.column_stack([i, j, i + segments]),
            np.column_stack([j, j + segments, i + segments]),
            np.column_stack([np.full(segments, cb), j, i]),
            np.column_stack([np.full(segments, ct), i + segments, j + segments]),
        ]
    )
    return verts, tris


def uv_sphere_mesh(n_lat: int = 8, n_lon: int = 12):
    """Closed unit sphere with all vertices on the sphere (so it is inscribed)."""
    lat = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    verts = [[0.0, 0.0, 1.0]]
    for th in lat:
        for ph in lon:
            verts.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    verts.append([0.0, 0.0, -1.0])
    verts = np.array(verts)
    south = len(verts) - 1
    tris = []
    for k in range(n_lon):
        k2 = (k + 1) % n_lon
        tris.append([0, 1 + k, 1 + k2])
        base = 1 + (n_lat - 2) * n_lon
        tris.append([south, base + k2, base + k])
    for r in range(n_lat - 2):
        a, b = 1 + r * n_lon, 1 + (r + 1) * n_lon
        for k in range(n_lon):
            k2 = (k + 1) % n_lon
            tris.append([a + k, b + k, b + k2])
            tris.append([a + k, b + k2, a + k2])
    return verts, np.array(tris)


def frustum_mesh(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, segments: int = 10):
    """Closed tapered cylinder from p0 (radius r0) to p1 (radius r1)."""
    axis = p1 - p0
    axis = axis / np.linalg.norm(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
    verts = np.vstack([p0 + r0 * ring, p1 + r1 * ring, [p0], [p1]])
    i = np.arange(segments)
    j = (i + 1) % segments
    c0, c1 = 2 * segments, 2 * segments + 1
    tris = np.vstack(
        [
            np.column_stack([i, j, i + segments]),
            np.column_stack([j, j + segments, i + segments]),
            np.column_stack([np.full(segments, c0), j, i]),
            np.column_stack([np.full(segments, c1), i + segments, j + segments]),
        ]
    )
    return verts, tris


def _crown_direction(azimuth: float, latitude: float) -> np.ndarray:
    return np.array(
        [np.cos(latitude) * np.cos(azimuth), np.cos(latitude) * np.sin(azimuth), np.sin(latitude)]
    )


def _sample_branches(rng: np.random.Generator, params: TreeParams) -> np.ndarray:
    """Scaffold limbs as rows of (start, end, start radius, end radius).

    Main branches start at the trunk top, spread evenly in azimuth with jitter,
    and end near the interior/shell boundary. Secondary branches fork from the
    outer half of a main branch and end inside the shell.
    """
    n = params.n_main_branches
    rows = []
    base = np.array([0.0, 0.0, params.trunk_height])
    r_main = params.branch_radius
    for k in range(n):
        az = 2 * np.pi * (k + rng.uniform(-0.25, 0.25)) / n
        lat = np.radians(rng.uniform(-15, 45))
        s_end = rng.uniform(params.shell_inner - 0.05, params.shell_inner + 0.1)
        tip = _crown_point_towards(params, s_end, az, lat)
        rows.append([*base, *tip, r_main, r_main / 2])
        for _ in range(params.n_sub_branches):
            t = rng.uniform(0.4, 0.85)
            start = base + t * (tip - base)
            sub_az = az + np.radians(rng.uniform(-50, 50))
            sub_lat = np.clip(lat + np.radians(rng.uniform(-35, 35)), -np.pi / 3, np.pi / 2.2)
            s_sub = rng.uniform(params.shell_inner + 0.1, 0.95)
            end = _crown_point_towards(params, s_sub, sub_az, sub_lat)
            r_start = r_main * (1 - t / 2) * 0.7
            rows.append([*start, *end, r_start, r_start / 2])
    return np.array(rows).reshape(-1, 8)


def _distance_to_segments(point: np.ndarray, branches: np.ndarray) -> np.ndarray:
    a, b = branches[:, :3], branches[:, 3:6]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", point - a, ab) / np.einsum("ij,ij->i", ab, ab), 0, 1)
    return np.linalg.norm(point - (a + t[:, None] * ab), axis=1)


def _leaf_quads(rng: np.random.Generator, centres: np.ndarray, size: float):
    """One square per centre, with a uniformly random orientation."""
    n = len(centres)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3, 3))
    normal = _unit_vectors(rng, n)
    # Any vector not parallel to the normal gives an in-plane axis; a random one
    # also randomises the rotation of the square about its normal.
    helper = _unit_vectors(rng, n)
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(normal, u)
    h = size / 2
    corners = np.stack(
        [centres - h * u - h * v, centres + h * u - h * v, centres + h * u + h * v, centres - h * u + h * v],
        axis=1,
    )  # (n, 4, 3)
    base = 4 * np.arange(n)[:, None]
    tris = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
    return corners.reshape(-1, 3), tris, np.stack([u, v, normal], axis=1)


def _merge(parts):
    verts, tris, offset = [], [], 0
    for v, t in parts:
        verts.append(v)
        tris.append(t + offset)
        offset += len(v)
    return np.vstack(verts).astype(np.float32), np.vstack(tris).astype(np.uint32)


# --------------------------------------------------------------------------- fruit


def _sample_fruit(rng: np.random.Generator, params: TreeParams, branches: np.ndarray):
    n = params.n_fruits
    if n == 0:
        return np.zeros((0, 3)), np.zeros(0)
    # Keep every fruit fully inside the crown surface.
    s_max = 1 - params.fruit_radius / params.crown_semi_axes.min()
    n_in = int(round(params.fruit_interior_frac * n))
    is_interior = np.arange(n) < n_in
    centres = np.zeros((n, 3))
    s_all = np.zeros(n)
    min_gap = 2 * params.fruit_radius
    for i in range(n):
        lo, hi = (0.0, params.shell_inner) if is_interior[i] else (params.shell_inner, s_max)
        for _ in range(1000):
            s = _sample_s(rng, 1, lo, hi)
            p = _crown_points(rng, params, s)[0]
            if len(branches) and np.any(
                _distance_to_segments(p, branches) < branches[:, 6] + params.fruit_radius
            ):
                continue  # would sit inside a branch
            if i == 0 or np.min(np.linalg.norm(centres[:i] - p, axis=1)) >= min_gap:
                centres[i], s_all[i] = p, s[0]
                break
        else:
            raise RuntimeError("could not place fruit without overlap; too many fruits")
    return centres, s_all


# --------------------------------------------------------------------------- entry


def generate_tree(params: TreeParams | None = None, seed: int = 0) -> Tree:
    """Build a tree. Same params and seed give the same tree, bit for bit.

    Leaves, fruit and branches draw from independent random streams, so changing
    a leaf parameter leaves the fruit and the branches untouched. Fruit is placed
    clear of the branches, so branch parameters do move the fruit.
    """
    params = params or TreeParams()
    leaf_rng, fruit_rng, branch_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )

    n_leaves = params.n_leaves
    n_shell = int(round(params.leaf_shell_frac * n_leaves))
    s = np.concatenate(
        [
            _sample_s(leaf_rng, n_shell, params.shell_inner, 1.0),
            _sample_s(leaf_rng, n_leaves - n_shell, 0.0, 1.0),
        ]
    )
    leaf_centres = _crown_points(leaf_rng, params, s)

    branches = _sample_branches(branch_rng, params)
    parts = [cylinder_mesh(params.trunk_radius, params.trunk_height)]
    parts += [frustum_mesh(b[:3], b[3:6], b[6], b[7]) for b in branches]
    leaf_verts, leaf_tris, leaf_axes = _leaf_quads(leaf_rng, leaf_centres, params.leaf_size)
    parts.append((leaf_verts, leaf_tris))
    if params.opaque_shell:
        sv, st = uv_sphere_mesh(n_lat=24, n_lon=48)
        if params.crown_shape == "dome":
            # Upper hemisphere onto the dome surface, lower one flattened into the base.
            r2 = np.minimum(sv[:, 0] ** 2 + sv[:, 1] ** 2, 1.0)
            sv = np.column_stack(
                [sv[:, :2], np.where(sv[:, 2] > 0, (1 - r2) ** params.crown_exponent, 0.0)]
            )
        parts.append((params.crown_origin + sv * params.crown_scale, st))
    vertices, triangles = _merge(parts)

    fruit_centres, fruit_s = _sample_fruit(fruit_rng, params, branches)
    return Tree(
        params, seed, vertices, triangles, leaf_centres, branches, fruit_centres, fruit_s, leaf_axes
    )
