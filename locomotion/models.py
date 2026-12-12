"""MJCF models: terrain, four-wheel skid-steer rover, 18-DoF hexapod.

Units are metres, kilograms, seconds, radians. The world frame is that of the
tree simulator: ground near z = 0, trunk on the z axis. Each robot's root body
is called ``chassis``; its frame is x forward, y left, z up, and the camera sits
on its z axis.

Robot geoms collide with the world only, never with each other.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np


# --------------------------------------------------------------------------- terrain


@dataclass(frozen=True)
class TerrainParams:
    kind: str = "flat"  # "flat", "ridged", "hose" or "orchard"
    half_extent: float = 3.5  # the ground is a square of this half side [m]
    friction: float = 1.0  # sliding friction coefficient of every contact
    contact_time: float = 0.01  # how fast a contact stiffens [s]; MuJoCo's default 0.02 let feet sink over 1 cm
    trunk_radius: float = 0.08
    trunk_height: float = 0.5
    # ridged: parallel sinusoidal ridges
    ridge_height: float = 0.10  # trough to crest [m]
    ridge_wavelength: float = 0.8  # crest to crest [m]
    ridge_cell: float = 0.02  # height-field resolution [m]
    # hose: a fixed rigid cylinder lying on flat ground
    hose_radius: float = 0.008
    hose_offset_range: tuple[float, float] = (0.3, 1.4)  # distance from the trunk axis [m]
    # orchard: random cluttered ground. Pairs are (low, high) of a uniform draw.
    rough_std: float = 0.015  # standard deviation of the soil roughness [m]
    rough_corr: float = 0.15  # its correlation length [m]
    ridge_sigma: tuple[float, float] = (0.12, 0.25)  # half-width of rings and furrows [m]
    basin_prob: float = 0.7  # irrigation basin: a ring ridge around the trunk
    basin_radius: tuple[float, float] = (1.0, 1.7)
    basin_height: tuple[float, float] = (0.05, 0.15)
    bed_prob: float = 0.5  # raised bed along the tree row, through the trunk
    bed_half_width: tuple[float, float] = (0.8, 1.2)
    bed_height: tuple[float, float] = (0.08, 0.20)
    furrow_prob: float = 0.5  # a furrow on each side of the row
    furrow_offset: tuple[float, float] = (1.6, 2.2)
    furrow_depth: tuple[float, float] = (0.05, 0.12)
    n_stones: tuple[int, int] = (4, 12)
    stone_radius: tuple[float, float] = (0.04, 0.12)  # horizontal semi-axes [m]
    stone_height: tuple[float, float] = (0.03, 0.08)  # vertical semi-axis [m]
    n_branches: tuple[int, int] = (0, 3)  # fallen sticks lying on the ground
    branch_radius: tuple[float, float] = (0.01, 0.025)
    branch_length: tuple[float, float] = (0.5, 1.5)
    n_hoses: tuple[int, int] = (1, 2)  # drip lines along the row
    orchard_hose_offset: tuple[float, float] = (0.2, 0.8)  # from the trunk axis [m]
    n_lemons: tuple[int, int] = (5, 20)  # loose fruit on the ground, free to roll
    lemon_radius: float = 0.03
    lemon_mass: float = 0.12
    clutter_radius: float = 2.2  # stones, sticks and lemons fall within this of the trunk [m]
    start_clear: float = 0.7  # nothing is dropped this close to the robot's start [m]
    start_xy: tuple[float, float] = (0.0, -2.4)  # must match the task's start

    def __post_init__(self) -> None:
        if self.kind not in ("flat", "ridged", "hose", "orchard"):
            raise ValueError("terrain kind must be 'flat', 'ridged', 'hose' or 'orchard'")

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, eq=False)
class Terrain:
    params: TerrainParams
    direction: float = 0.0  # ridged: direction across the ridges; hose: its normal [rad]
    offset: float = 0.0  # ridged: phase shift [m]; hose: distance from the trunk axis [m]
    # orchard only
    grid: np.ndarray | None = None  # (n, n) ground height, rows along y, columns along x
    features: dict = field(default_factory=dict)  # what was drawn, for the record
    stones: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))  # x, y, a, b, c, yaw
    branches: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))  # x0, y0, x1, y1, radius
    hoses: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # x0, y0, x1, y1
    lemons: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # x, y

    def height(self, x, y):
        """Ground height at world (x, y). Hoses, stones and sticks are not part of it."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        p = self.params
        if p.kind == "orchard":
            n = self.grid.shape[0]
            e = p.half_extent
            fx = np.clip((x + e) / (2 * e) * (n - 1), 0, n - 1 - 1e-9)
            fy = np.clip((y + e) / (2 * e) * (n - 1), 0, n - 1 - 1e-9)
            ix, iy = fx.astype(int), fy.astype(int)
            tx, ty = fx - ix, fy - iy
            g = self.grid
            return ((1 - ty) * ((1 - tx) * g[iy, ix] + tx * g[iy, ix + 1])
                    + ty * ((1 - tx) * g[iy + 1, ix] + tx * g[iy + 1, ix + 1]))
        if p.kind != "ridged":
            return np.zeros(np.broadcast(x, y).shape)
        d = x * np.cos(self.direction) + y * np.sin(self.direction) + self.offset
        return p.ridge_height / 2 * (1 + np.cos(2 * np.pi * d / p.ridge_wavelength))

    def describe(self) -> dict:
        out = {**self.params.describe(), "direction": self.direction, "offset": self.offset}
        if self.params.kind == "orchard":
            out["features"] = {**self.features, "n_stones": len(self.stones),
                               "n_branches": len(self.branches), "n_hoses": len(self.hoses),
                               "n_lemons": len(self.lemons),
                               "height_range_m": float(self.grid.max() - self.grid.min())}
        return out


def sample_terrain(params: TerrainParams, seed: int) -> Terrain:
    """Draw the direction and offset of the ridges or of the hose. Flat has none."""
    rng = np.random.default_rng(seed)
    direction = float(rng.uniform(0, np.pi))
    if params.kind == "ridged":
        return Terrain(params, direction, float(rng.uniform(0, params.ridge_wavelength)))
    if params.kind == "hose":
        return Terrain(params, direction, float(rng.uniform(*params.hose_offset_range)))
    if params.kind == "orchard":
        return _sample_orchard(params, rng, direction)
    return Terrain(params)


def _smooth_noise(rng: np.random.Generator, n: int, cell: float, corr: float) -> np.ndarray:
    """Unit-variance random field with a Gaussian spectrum of the given correlation length."""
    k = 2 * np.pi * np.fft.fftfreq(n, d=cell)
    kx, ky = np.meshgrid(k, k)
    spectrum = np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(kx**2 + ky**2) * corr**2 / 4)
    out = np.real(np.fft.ifft2(spectrum))
    return out / out.std()


def _sample_orchard(p: TerrainParams, rng: np.random.Generator, row_dir: float) -> Terrain:
    """One random orchard ground. ``row_dir`` is the direction of the tree row."""
    e = p.half_extent
    n = int(round(2 * e / p.ridge_cell)) + 1
    ticks = np.linspace(-e, e, n)
    xx, yy = np.meshgrid(ticks, ticks)
    rho = np.hypot(xx, yy)
    across = -xx * np.sin(row_dir) + yy * np.cos(row_dir)  # signed distance from the row line
    grid = p.rough_std * _smooth_noise(rng, n, p.ridge_cell, p.rough_corr)
    sigma = float(rng.uniform(*p.ridge_sigma))
    features = {"row_direction": row_dir, "ridge_sigma": sigma}
    if rng.uniform() < p.bed_prob:
        w, h = rng.uniform(*p.bed_half_width), rng.uniform(*p.bed_height)
        grid += h * 0.5 * (1 - np.tanh((np.abs(across) - w) / sigma))
        features["bed"] = {"half_width": float(w), "height": float(h)}
    if rng.uniform() < p.basin_prob:
        r, h = rng.uniform(*p.basin_radius), rng.uniform(*p.basin_height)
        grid += h * np.exp(-((rho - r) ** 2) / (2 * sigma**2))
        features["basin"] = {"radius": float(r), "height": float(h)}
    if rng.uniform() < p.furrow_prob:
        off, d = rng.uniform(*p.furrow_offset), rng.uniform(*p.furrow_depth)
        grid -= d * np.exp(-((np.abs(across) - off) ** 2) / (2 * sigma**2))
        features["furrows"] = {"offset": float(off), "depth": float(d)}
    grid -= grid.min()

    start = np.array(p.start_xy)

    def scatter(count: int) -> np.ndarray:
        out = []
        while len(out) < count:
            xy = rng.uniform(-p.clutter_radius, p.clutter_radius, size=2)
            if (p.trunk_radius + 0.2 < np.linalg.norm(xy) < p.clutter_radius
                    and np.linalg.norm(xy - start) > p.start_clear):
                out.append(xy)
        return np.array(out).reshape(-1, 2)

    def count(pair) -> int:
        return int(rng.integers(pair[0], pair[1] + 1))

    xy = scatter(count(p.n_stones))
    stones = np.column_stack([xy, rng.uniform(*p.stone_radius, size=(len(xy), 2)),
                              rng.uniform(*p.stone_height, size=len(xy)),
                              rng.uniform(0, np.pi, size=len(xy))])
    mid = scatter(count(p.n_branches))
    ang = rng.uniform(0, np.pi, size=len(mid))
    half = rng.uniform(*p.branch_length, size=len(mid))[:, None] / 2 * np.column_stack([np.cos(ang), np.sin(ang)])
    branches = np.column_stack([mid - half, mid + half, rng.uniform(*p.branch_radius, size=len(mid))])
    along = np.array([np.cos(row_dir), np.sin(row_dir)])
    normal = np.array([-along[1], along[0]])
    hoses = []
    for _ in range(count(p.n_hoses)):
        off = rng.uniform(*p.orchard_hose_offset) * rng.choice([-1.0, 1.0])
        hoses.append([*(off * normal - 0.98 * e * along), *(off * normal + 0.98 * e * along)])
    lemons = scatter(count(p.n_lemons))
    return Terrain(p, row_dir, 0.0, grid, features, stones, branches,
                   np.array(hoses).reshape(-1, 4), lemons)


def _terrain_xml(terrain: Terrain) -> tuple[str, str]:
    """(asset xml, worldbody xml) for the ground, the trunk and the hose."""
    p = terrain.params
    e = p.half_extent
    asset, world = "", ""
    if p.kind in ("ridged", "orchard"):
        n = int(round(2 * e / p.ridge_cell)) + 1
        top = p.ridge_height if p.kind == "ridged" else float(terrain.grid.max())
        asset = (f'<hfield name="ground" nrow="{n}" ncol="{n}" '
                 f'size="{e} {e} {top} 0.1"/>')
        world += '<geom name="ground" type="hfield" hfield="ground" class="world" material="soil"/>'
    else:
        world += f'<geom name="ground" type="plane" size="{e} {e} 0.1" class="world" material="soil"/>'
    base = float(terrain.height(0.0, 0.0))
    world += (f'<geom name="trunk" type="cylinder" class="world" rgba="0.4 0.26 0.13 1" '
              f'fromto="0 0 {base - 0.1 if base else 0} 0 0 {base + p.trunk_height}" '
              f'size="{p.trunk_radius}"/>')
    for x, y, a, b, c, yaw in terrain.stones:
        z = float(terrain.height(x, y)) + 0.3 * c  # partly buried
        world += (f'<geom type="ellipsoid" class="world" rgba="0.3 0.3 0.29 1" '
                  f'pos="{x:.4f} {y:.4f} {z:.4f}" size="{a:.4f} {b:.4f} {c:.4f}" euler="0 0 {yaw:.4f}"/>')
    for x0, y0, x1, y1, r in terrain.branches:
        z0, z1 = (float(terrain.height(x0, y0)) + r, float(terrain.height(x1, y1)) + r)
        world += (f'<geom type="capsule" class="world" rgba="0.35 0.25 0.15 1" size="{r:.4f}" '
                  f'fromto="{x0:.4f} {y0:.4f} {z0:.4f} {x1:.4f} {y1:.4f} {z1:.4f}"/>')
    for x0, y0, x1, y1 in terrain.hoses:
        # Short capsules that follow the ground, since a hose drapes over it.
        m = max(2, int(np.hypot(x1 - x0, y1 - y0) / 0.2))
        xs, ys = np.linspace(x0, x1, m + 1), np.linspace(y0, y1, m + 1)
        zs = terrain.height(xs, ys) + p.hose_radius
        for k in range(m):
            world += (f'<geom type="capsule" class="world" rgba="0.1 0.1 0.1 1" size="{p.hose_radius}" '
                      f'fromto="{xs[k]:.4f} {ys[k]:.4f} {zs[k]:.4f} {xs[k+1]:.4f} {ys[k+1]:.4f} {zs[k+1]:.4f}"/>')
    if p.kind == "hose":
        c, s = np.cos(terrain.direction), np.sin(terrain.direction)
        mid = terrain.offset * np.array([c, s])
        half = e * np.array([-s, c])
        a, b = mid - half, mid + half
        z = p.hose_radius
        world += (f'<geom name="hose" type="cylinder" class="world" rgba="0.1 0.1 0.1 1" '
                  f'fromto="{a[0]} {a[1]} {z} {b[0]} {b[1]} {z}" size="{p.hose_radius}"/>')
    return asset, world


def _terrain_mesh_xml(terrain: Terrain, cell: float) -> tuple[str, str]:
    """A coarse, visual-only triangle mesh of the ground, for line drawings."""
    e = terrain.params.half_extent
    n = int(round(2 * e / cell)) + 1
    ticks = np.linspace(-e, e, n)
    xx, yy = np.meshgrid(ticks, ticks)
    verts = np.column_stack([xx.ravel(), yy.ravel(), np.asarray(terrain.height(xx, yy)).ravel()])
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
    a = (j * n + i).ravel()
    faces = np.concatenate([np.column_stack([a, a + 1, a + n + 1]), np.column_stack([a, a + n + 1, a + n])])
    faces = np.concatenate([faces, faces[:, ::-1]])  # both sides, so it shows from below too
    vtxt = " ".join(f"{v:.4f}" for v in verts.ravel())
    ftxt = " ".join(str(int(v)) for v in faces.ravel())
    return (f'<mesh name="terrain_wire" inertia="shell" vertex="{vtxt}" face="{ftxt}"/>',
            '<geom name="terrain_wire" type="mesh" mesh="terrain_wire" contype="0" conaffinity="0" '
            'rgba="0.5 0.42 0.33 1"/>')


def _lemons_xml(terrain: Terrain) -> str:
    """Loose fruit: free bodies that touch the ground and the robot, not each other."""
    p, out = terrain.params, ""
    for i, (x, y) in enumerate(terrain.lemons):
        z = float(terrain.height(x, y)) + p.lemon_radius + 0.005
        out += (f'<body name="lemon{i}" pos="{x:.4f} {y:.4f} {z:.4f}"><freejoint/>'
                f'<geom name="lemon{i}" type="sphere" size="{p.lemon_radius}" mass="{p.lemon_mass}" '
                f'contype="1" conaffinity="2" friction="{p.friction} 0.005 0.002" '
                f'rgba="0.95 0.85 0.1 1"/></body>')
    return out


def _fill_hfield(model: mujoco.MjModel, terrain: Terrain) -> None:
    p = terrain.params
    if p.kind == "orchard":
        model.hfield_data[:] = (terrain.grid / terrain.grid.max()).astype(np.float32).ravel()
        return
    n = model.hfield_nrow[0]
    ticks = np.linspace(-p.half_extent, p.half_extent, n)
    xx, yy = np.meshgrid(ticks, ticks)  # row index runs along y, column along x
    model.hfield_data[:] = (terrain.height(xx, yy) / p.ridge_height).astype(np.float32).ravel()


# --------------------------------------------------------------------------- rover


@dataclass(frozen=True)
class RoverParams:
    """Four-wheel skid-steer rover with a rocker on each side.

    Each rocker carries a front and a rear wheel with its own gearmotor and
    pivots about a lateral axis through the chassis. A differential couples the
    two rockers (one goes up as the other goes down), so the chassis sits at
    their average pitch and all four wheels stay on uneven ground.
    """

    total_mass: float = 12.0  # the chassis frame takes whatever the parts below leave
    wheel_radius: float = 0.10
    wheel_half_width: float = 0.03  # tyre with a rounded profile (an ellipsoid)
    wheelbase: float = 0.30  # front axle to rear axle; short against the track so it can skid-turn
    track: float = 0.44  # left wheel centres to right wheel centres
    axle_drop: float = 0.03  # axles below the rocker pivot
    tub_half: tuple[float, float, float] = (0.20, 0.13, 0.04)  # chassis tub [m]
    tub_rise: float = 0.02  # tub centre above the rocker pivot
    rocker_range: float = 0.35  # rocker travel either way [rad]
    rocker_damping: float = 0.5  # [N m s/rad]
    camera_height: float = 0.30  # above flat ground
    # Mass budget [kg]
    battery_mass: float = 2.5
    electronics_mass: float = 0.8
    motor_mass: float = 0.6  # each of four gearmotors
    rocker_mass: float = 0.4  # each of two rocker arms
    tyre_mass: float = 0.40  # each
    hub_mass: float = 0.15  # each
    camera_mass: float = 0.3  # camera and mast
    # Drive
    max_wheel_speed: float = 5.0  # rad/s (0.5 m/s)
    max_wheel_torque: float = 12.0  # N m
    wheel_kv: float = 20.0  # velocity servo gain
    n_spokes: int = 5

    kind: str = field(default="rover", init=False)

    @property
    def rest_height(self) -> float:
        """Rocker pivot (the chassis origin) above flat ground."""
        return self.wheel_radius + self.axle_drop

    @property
    def half_width(self) -> float:
        return self.track / 2 + self.wheel_half_width

    @property
    def steered(self) -> bool:
        return False

    @property
    def wheel_xy(self) -> np.ndarray:
        """(4, 2) wheel centres in the chassis frame, in actuator order: fl, rl, fr, rr."""
        x, y = self.wheelbase / 2, self.track / 2
        return np.array([[x, y], [-x, y], [x, -y], [-x, -y]])

    @property
    def extra_parts_mass(self) -> float:
        return 0.0

    @property
    def frame_mass(self) -> float:
        parts = (self.battery_mass + self.electronics_mass + self.camera_mass + 4 * self.motor_mass
                 + 2 * self.rocker_mass + 4 * (self.tyre_mass + self.hub_mass)
                 + self.extra_parts_mass)
        if parts >= self.total_mass:
            raise ValueError("the rover's parts weigh more than its total mass")
        return self.total_mass - parts

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SteerRoverParams(RoverParams):
    """The same rover with every wheel steered about its own vertical kingpin.

    Each rocker end reaches out over its wheel and carries a steering servo. A
    one-sided fork hangs from the servo and holds the wheel, whose drive motor
    sits in the hub. The kingpin passes through the wheel centre, so a wheel
    turns on the spot without scrubbing sideways. With four steered wheels the
    chassis can move in any direction and turn about any point; the price is
    four more actuators and their mass.
    """

    total_mass: float = 13.5
    track: float = 0.48  # wider, so that a wheel turned sideways clears the tub
    kingpin_height: float = 0.11  # steering servo above the rocker pivot
    fork_offset: float = 0.045  # fork leg inboard of the wheel centre
    steer_range: float = 2.2  # either way [rad]; well above 90 degrees, so any heading is reachable
    steer_mass: float = 0.35  # each steering servo
    fork_mass: float = 0.15  # each
    steer_kp: float = 60.0  # position servo gains
    steer_kv: float = 3.0
    max_steer_torque: float = 8.0  # N m
    max_steer_speed: float = 6.0  # servo no-load speed [rad/s]; checked, not enforced

    kind: str = field(default="steer_rover", init=False)

    @property
    def steered(self) -> bool:
        return True

    @property
    def extra_parts_mass(self) -> float:
        return 4 * (self.steer_mass + self.fork_mass)


VISUAL = 'contype="0" conaffinity="0"'  # drawn and weighed, but touches nothing


def _wheel_xml(p: RoverParams, name: str, outward: float) -> str:
    """Tyre (the only part that touches the ground), hub and spokes on the outer face."""
    w, r = p.wheel_half_width, p.wheel_radius
    face = outward * (w - 0.003)
    hub_mass = p.hub_mass + (p.motor_mass if p.steered else 0.0)  # hub motor
    out = (f'<joint name="wheel_{name}" type="hinge" axis="0 1 0" armature="0.005"/>'
           f'<geom name="tyre_{name}" type="ellipsoid" size="{r} {w} {r}" mass="{p.tyre_mass}" '
           f'class="robot" rgba="0.15 0.15 0.15 1"/>'
           f'<geom type="cylinder" fromto="0 {-w - 0.004} 0 0 {w + 0.004} 0" size="{0.35 * r:.4f}" '
           f'mass="{hub_mass}" {VISUAL} rgba="0.6 0.6 0.6 1"/>')
    mid, half = 0.55 * r, 0.25 * r
    for k in range(p.n_spokes):
        a = 2 * np.pi * k / p.n_spokes
        out += (f'<geom type="box" size="{half:.4f} 0.003 0.006" mass="0.0001" {VISUAL} '
                f'pos="{mid * np.cos(a):.4f} {face:.4f} {-mid * np.sin(a):.4f}" euler="0 {a:.4f} 0" '
                f'rgba="0.6 0.6 0.6 1"/>')
    return out


def _rover_xml(p: RoverParams, start: np.ndarray, yaw: float) -> tuple[str, str, str]:
    hx, hy, hz = p.tub_half
    cam_z = p.camera_height - p.rest_height
    top = p.tub_rise + hz
    pivot_y = hy + 0.03  # rockers sit just outside the tub
    body = (f'<body name="chassis" pos="{start[0]} {start[1]} {start[2]}" euler="0 0 {yaw}">'
            f'<freejoint name="root"/>'
            f'<geom name="tub" type="box" pos="0 0 {p.tub_rise}" size="{hx} {hy} {hz}" '
            f'mass="{p.frame_mass:.4f}" class="robot" rgba="0.85 0.45 0.1 1"/>'
            f'<geom name="battery" type="box" pos="-0.06 0 {p.tub_rise - 0.01}" size="0.08 0.06 0.025" '
            f'mass="{p.battery_mass}" {VISUAL}/>'
            f'<geom name="electronics" type="box" pos="0.09 0 {top + 0.015}" size="0.07 0.05 0.015" '
            f'mass="{p.electronics_mass}" {VISUAL}/>'
            f'<geom name="differential" type="cylinder" fromto="0 {-pivot_y} 0 0 {pivot_y} 0" size="0.008" '
            f'mass="0.0001" {VISUAL}/>'
            f'<geom type="cylinder" fromto="0 0 {top} 0 0 {cam_z}" size="0.012" '
            f'mass="{p.camera_mass / 3:.4f}" {VISUAL}/>'
            f'<body name="camera" pos="0 0 {cam_z}">'
            f'<geom type="box" size="0.02 0.02 0.01" mass="{2 * p.camera_mass / 3:.4f}" {VISUAL} rgba="0 0 0 1"/>'
            f'<camera name="up" pos="0 0 0.012" xyaxes="1 0 0 0 -1 0" fovy="40"/>'
            f'</body>')
    actuators, steer_actuators = "", ""
    wheel_y = p.track / 2 - pivot_y  # wheel centre outboard of the rocker arm
    for side, sy in (("l", 1.0), ("r", -1.0)):
        body += (f'<body name="rocker_{side}" pos="0 {sy * pivot_y} 0">'
                 f'<joint name="rocker_{side}" type="hinge" axis="0 1 0" damping="{p.rocker_damping}" '
                 f'range="{-p.rocker_range} {p.rocker_range}"/>')
        for end, sx in (("f", 1.0), ("r", -1.0)):
            name = f"{end}{side}"
            ax, az = sx * p.wheelbase / 2, -p.axle_drop
            actuators += (f'<velocity name="wheel_{name}" joint="wheel_{name}" kv="{p.wheel_kv}" '
                          f'ctrlrange="{-p.max_wheel_speed} {p.max_wheel_speed}" '
                          f'forcerange="{-p.max_wheel_torque} {p.max_wheel_torque}"/>')
            if p.steered:
                body += _steered_corner_xml(p, name, ax, sy, wheel_y)
                steer_actuators += (
                    f'<position name="steer_{name}" joint="steer_{name}" kp="{p.steer_kp}" '
                    f'kv="{p.steer_kv}" ctrlrange="{-p.steer_range} {p.steer_range}" '
                    f'forcerange="{-p.max_steer_torque} {p.max_steer_torque}"/>')
                continue
            body += (f'<geom type="capsule" fromto="0 0 0 {ax} 0 {az}" size="0.012" '
                     f'mass="{p.rocker_mass / 2}" class="robot"/>'
                     f'<geom name="motor_{name}" type="cylinder" fromto="{ax} {-sy * 0.03} {az} {ax} {sy * 0.02} {az}" '
                     f'size="0.024" mass="{p.motor_mass}" {VISUAL}/>'
                     f'<geom name="axle_{name}" type="cylinder" fromto="{ax} {sy * 0.02} {az} {ax} {sy * wheel_y} {az}" '
                     f'size="0.006" mass="0.0001" {VISUAL}/>'
                     f'<body name="wheel_{name}" pos="{ax} {sy * wheel_y} {az}">'
                     + _wheel_xml(p, name, sy) + '</body>')
        body += '</body>'
    # The differential: the rockers turn by equal and opposite angles about the chassis.
    extra = '<equality><joint joint1="rocker_l" joint2="rocker_r" polycoef="0 -1 0 0 0"/></equality>'
    return body + "</body>", actuators + steer_actuators, extra


def _steered_corner_xml(p: SteerRoverParams, name: str, ax: float, sy: float, wheel_y: float) -> str:
    """Rocker end, steering servo, fork and wheel of one corner, in the rocker frame."""
    zt = p.kingpin_height
    drop = -(zt + p.axle_drop)  # axle below the servo
    fy = -sy * p.fork_offset  # the fork leg runs down the inboard side of the wheel
    return (
        f'<geom type="capsule" fromto="0 0 0 {ax} 0 {zt}" size="0.012" mass="{p.rocker_mass / 4}" '
        f'class="robot"/>'
        f'<geom type="capsule" fromto="{ax} 0 {zt} {ax} {sy * wheel_y} {zt}" size="0.012" '
        f'mass="{p.rocker_mass / 4}" class="robot"/>'
        f'<body name="steer_{name}" pos="{ax} {sy * wheel_y} {zt}">'
        f'<joint name="steer_{name}" type="hinge" axis="0 0 1" armature="0.01" damping="0.2" '
        f'range="{-p.steer_range} {p.steer_range}"/>'
        f'<geom name="servo_{name}" type="cylinder" fromto="0 0 -0.01 0 0 0.05" size="0.022" '
        f'mass="{p.steer_mass}" {VISUAL}/>'
        f'<geom type="capsule" fromto="0 0 -0.015 0 {fy} -0.015" size="0.007" '
        f'mass="{p.fork_mass / 3:.4f}" {VISUAL}/>'
        f'<geom type="capsule" fromto="0 {fy} -0.015 0 {fy} {drop}" size="0.007" '
        f'mass="{2 * p.fork_mass / 3:.4f}" {VISUAL}/>'
        f'<geom name="axle_{name}" type="cylinder" fromto="0 {fy} {drop} 0 0 {drop}" size="0.006" '
        f'mass="0.0001" {VISUAL}/>'
        f'<body name="wheel_{name}" pos="0 0 {drop}">' + _wheel_xml(p, name, sy) + '</body>'
        f'</body>')


# --------------------------------------------------------------------------- hexapod


@dataclass(frozen=True)
class HexapodParams:
    """Six legs of three hinges each: hip yaw (coxa), hip pitch (femur) and knee (tibia).

    Every hinge has its own servo, drawn on its axis: the hip-yaw servo sits in
    the body, the hip-pitch servo at the end of the coxa bracket and the knee
    servo at the end of the femur.
    """

    total_mass: float = 12.0  # the body frame takes whatever the parts below leave
    body_half: tuple[float, float, float] = (0.22, 0.12, 0.04)
    coxa: float = 0.06  # coxa axis to femur axis
    femur: float = 0.18  # femur axis to tibia axis
    tibia: float = 0.30  # tibia axis to foot centre
    foot_radius: float = 0.025
    # Mass budget [kg]
    servo_mass: float = 0.35  # each of 18
    coxa_mass: float = 0.05  # bracket between the two hip servos
    femur_mass: float = 0.10
    tibia_mass: float = 0.10  # with the rubber foot
    battery_mass: float = 2.0
    electronics_mass: float = 0.6
    camera_mass: float = 0.3  # camera and mast
    # Joint travel [rad]. Zero is the leg stretched out level.
    coxa_range: tuple[float, float] = (-1.0, 1.0)
    femur_range: tuple[float, float] = (-1.6, 1.6)
    tibia_range: tuple[float, float] = (0.1, 2.8)
    max_joint_speed: float = 6.0  # servo no-load speed [rad/s]; checked, not enforced
    leg_x: tuple[float, float, float] = (0.20, 0.0, -0.20)  # mounts along the body
    leg_yaw_deg: tuple[float, float, float] = (45.0, 90.0, 135.0)  # left side; right mirrored
    stance_reach: float = 0.24  # neutral foot distance from the coxa axis
    body_height: float = 0.22  # body centre above flat ground when standing
    camera_height: float = 0.30
    joint_kp: float = 300.0  # position servo gain [N m/rad]
    joint_kv: float = 4.0  # velocity gain of the same servo [N m s/rad]
    max_joint_torque: float = 25.0  # N m

    kind: str = field(default="hexapod", init=False)

    @property
    def rest_height(self) -> float:
        return self.body_height

    @property
    def leg_mass(self) -> float:
        """What moves with one leg: its links and the two servos they carry."""
        return self.coxa_mass + self.femur_mass + self.tibia_mass + 2 * self.servo_mass

    @property
    def frame_mass(self) -> float:
        parts = (18 * self.servo_mass + 6 * (self.coxa_mass + self.femur_mass + self.tibia_mass)
                 + self.battery_mass + self.electronics_mass + self.camera_mass)
        if parts >= self.total_mass:
            raise ValueError("the hexapod's parts weigh more than its total mass")
        return self.total_mass - parts

    @property
    def mounts(self) -> np.ndarray:
        """(6, 3): x, y of each coxa axis in the chassis frame and its yaw. Left legs first."""
        hy = self.body_half[1]
        left = [(x, hy, np.radians(a)) for x, a in zip(self.leg_x, self.leg_yaw_deg)]
        right = [(x, -hy, -np.radians(a)) for x, a in zip(self.leg_x, self.leg_yaw_deg)]
        return np.array(left + right)

    @property
    def neutral_feet(self) -> np.ndarray:
        """(6, 3) foot centres in the chassis frame when standing still."""
        m = self.mounts
        z = -(self.body_height - self.foot_radius)
        return np.column_stack([m[:, 0] + self.stance_reach * np.cos(m[:, 2]),
                                m[:, 1] + self.stance_reach * np.sin(m[:, 2]),
                                np.full(6, z)])

    @property
    def half_width(self) -> float:
        return float(np.abs(self.neutral_feet[:, 1]).max() + self.foot_radius)

    def describe(self) -> dict:
        return asdict(self)


def leg_ik(p: HexapodParams, foot: np.ndarray) -> np.ndarray:
    """Joint angles (coxa, femur, tibia) for foot centres given in the chassis frame.

    ``foot`` is (6, 3). Zero angles mean the leg stretched out horizontally.
    Targets out of reach are pulled onto the reachable shell.
    """
    m = p.mounts
    d = foot[:, :2] - m[:, :2]
    c, s = np.cos(m[:, 2]), np.sin(m[:, 2])
    lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]  # leg frame
    q1 = np.arctan2(ly, lx)
    r = np.hypot(lx, ly) - p.coxa
    z = foot[:, 2]
    dist = np.clip(np.hypot(r, z), abs(p.femur - p.tibia) + 1e-6, p.femur + p.tibia - 1e-6)
    beta = np.arccos((p.femur**2 + dist**2 - p.tibia**2) / (2 * p.femur * dist))
    gamma = np.arccos((p.femur**2 + p.tibia**2 - dist**2) / (2 * p.femur * p.tibia))
    elevation = np.arctan2(z, r) + beta
    # Hinges turn about +y, which lowers the limb for positive angles.
    return np.column_stack([q1, -elevation, np.pi - gamma])


def _hexapod_xml(p: HexapodParams, start: np.ndarray, yaw: float) -> tuple[str, str, str]:
    hx, hy, hz = p.body_half
    cam_z = p.camera_height - p.body_height
    servo = f'size="0.024" mass="{p.servo_mass}" {VISUAL}'
    body = (f'<body name="chassis" pos="{start[0]} {start[1]} {start[2]}" euler="0 0 {yaw}">'
            f'<freejoint name="root"/>'
            f'<geom name="frame" type="box" size="{hx} {hy} {hz}" mass="{p.frame_mass:.4f}" '
            f'class="robot" rgba="0.1 0.45 0.7 1"/>'
            f'<geom name="battery" type="box" pos="-0.05 0 0" size="0.09 0.05 0.025" '
            f'mass="{p.battery_mass}" {VISUAL}/>'
            f'<geom name="electronics" type="box" pos="0.10 0 {hz + 0.012}" size="0.06 0.05 0.012" '
            f'mass="{p.electronics_mass}" {VISUAL}/>'
            f'<geom type="cylinder" fromto="0 0 {hz} 0 0 {cam_z}" size="0.012" '
            f'mass="{p.camera_mass / 3:.4f}" {VISUAL}/>'
            f'<body name="camera" pos="0 0 {cam_z}">'
            f'<geom type="box" size="0.02 0.02 0.01" mass="{2 * p.camera_mass / 3:.4f}" {VISUAL} '
            f'rgba="0 0 0 1"/>'
            f'<camera name="up" pos="0 0 0.012" xyaxes="1 0 0 0 -1 0" fovy="40"/>'
            f'</body>')
    actuators = ""
    for i, (mx, my, myaw) in enumerate(p.mounts):
        def joint(name, axis, limits):
            return (f'<joint name="{name}{i}" type="hinge" axis="{axis}" armature="0.02" '
                    f'range="{limits[0]} {limits[1]}"/>')
        # Each servo is a cylinder on the axis it turns.
        body += (f'<geom name="servo_coxa{i}" type="cylinder" fromto="{mx} {my} -0.035 {mx} {my} 0.035" '
                 + servo + '/>'
                 f'<body name="leg{i}" pos="{mx} {my} 0" euler="0 0 {myaw}">'
                 + joint("coxa", "0 0 1", p.coxa_range)
                 + f'<geom type="capsule" fromto="0 0 0 {p.coxa} 0 0" size="0.018" mass="{p.coxa_mass}" '
                 f'class="robot"/>'
                 f'<geom name="servo_femur{i}" type="cylinder" fromto="{p.coxa} -0.03 0 {p.coxa} 0.03 0" '
                 + servo + '/>'
                 f'<body pos="{p.coxa} 0 0">'
                 + joint("femur", "0 1 0", p.femur_range)
                 + f'<geom type="capsule" fromto="0 0 0 {p.femur} 0 0" size="0.016" mass="{p.femur_mass}" '
                 f'class="robot"/>'
                 f'<geom name="servo_tibia{i}" type="cylinder" fromto="{p.femur} -0.03 0 {p.femur} 0.03 0" '
                 + servo + '/>'
                 f'<body pos="{p.femur} 0 0">'
                 + joint("tibia", "0 1 0", p.tibia_range)
                 + f'<geom type="capsule" fromto="0 0 0 {p.tibia} 0 0" size="0.012" '
                 f'mass="{p.tibia_mass - 0.02}" class="robot"/>'
                 f'<geom name="foot{i}" type="sphere" pos="{p.tibia} 0 0" size="{p.foot_radius}" mass="0.02" '
                 f'class="robot" rgba="0.1 0.1 0.1 1"/>'
                 f'<site name="foot{i}" pos="{p.tibia} 0 0" size="0.005"/>'
                 f'</body></body></body>')
        for name in ("coxa", "femur", "tibia"):
            actuators += (f'<position name="{name}{i}" joint="{name}{i}" kp="{p.joint_kp}" kv="{p.joint_kv}" '
                          f'forcerange="{-p.max_joint_torque} {p.max_joint_torque}"/>')
    return body + "</body>", actuators, ""


# --------------------------------------------------------------------------- assembly


def build(robot, terrain: Terrain, start_xy, yaw: float, timestep: float = 0.002,
          scenery: tuple[str, str] | None = None, look: dict | None = None):
    """Compile robot + terrain. Returns (model, data) with the robot standing at the start.

    ``scenery`` is optional (asset xml, worldbody xml) of things to look at that
    take no part in the physics, such as the tree crown (see scenery.py).
    ``look`` overrides the sky and soil colours (see style.py).
    """
    look = {"sky1": (0.55, 0.72, 0.95), "sky2": (0.95, 0.97, 1.0),
            "soil1": (0.55, 0.45, 0.35), "soil2": (0.5, 0.41, 0.32),
            "wire_terrain": None,  # cell size [m] of a coarse terrain mesh drawn instead of the ground
            "flat_light": False,  # no shading: every surface shows its own colour
            **(look or {})}
    col = {k: " ".join(f"{c:.3f}" for c in look[k]) for k in ("sky1", "sky2", "soil1", "soil2")}
    ambient, diffuse = ("1 1 1", "0 0 0") if look["flat_light"] else ("0.45 0.45 0.45", "0.5 0.5 0.5")
    sun = "0 0 0" if look["flat_light"] else "0.6 0.6 0.6"
    asset, world = _terrain_xml(terrain)
    z0 = float(terrain.height(*start_xy)) + robot.rest_height + 0.01
    if terrain.params.kind == "ridged":
        z0 = terrain.params.ridge_height + robot.rest_height + 0.01
    if terrain.params.kind == "orchard":
        d = np.linspace(-0.5, 0.5, 21)
        dx, dy = np.meshgrid(d, d)
        z0 = float(terrain.height(start_xy[0] + dx, start_xy[1] + dy).max()) + robot.rest_height + 0.01
    start = np.array([start_xy[0], start_xy[1], z0])
    make = _hexapod_xml if robot.kind == "hexapod" else _rover_xml
    body, actuators, extra = make(robot, start, yaw)
    mu = terrain.params.friction
    solref = terrain.params.contact_time
    extra_asset, extra_world = scenery or ("", "")
    if look["wire_terrain"]:
        # Draw a coarse mesh of the ground and hide the real one (group 3 is not rendered).
        mesh_asset, mesh_world = _terrain_mesh_xml(terrain, float(look["wire_terrain"]))
        extra_asset, extra_world = extra_asset + mesh_asset, extra_world + mesh_world
        world = world.replace('<geom name="ground" ', '<geom name="ground" group="3" ', 1)
    xml = f"""
<mujoco model="{robot.kind}_{terrain.params.kind}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast"/>
  <default>
    <default class="world">
      <geom contype="0" conaffinity="1" friction="{mu} 0.005 0.0001" solref="{solref} 1" rgba="0.55 0.45 0.35 1"/>
    </default>
    <default class="robot">
      <geom contype="3" conaffinity="0" friction="{mu} 0.005 0.0001" solref="{solref} 1"/>
    </default>
  </default>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <headlight ambient="{ambient}" diffuse="{diffuse}" specular="0 0 0"/>
    <quality numslices="16" numstacks="8" numquads="2"/>
    <map znear="0.005"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="{col['sky1']}" rgb2="{col['sky2']}" width="256" height="1536"/>
    <texture name="soil" type="2d" builtin="checker" rgb1="{col['soil1']}" rgb2="{col['soil2']}" width="256" height="256"/>
    <material name="soil" texture="soil" texrepeat="14 14" reflectance="0"/>
    {asset}{extra_asset}
  </asset>
  <worldbody>
    <light pos="2 -3 8" dir="-0.2 0.3 -1" diffuse="{sun}" castshadow="true"/>
    {world}
    {extra_world}
    {body}
    {_lemons_xml(terrain)}
  </worldbody>
  <actuator>{actuators}</actuator>
  {extra}
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    if terrain.params.kind in ("ridged", "orchard"):
        _fill_hfield(model, terrain)
    data = mujoco.MjData(model)
    if robot.kind == "hexapod":
        q0 = leg_ik(robot, robot.neutral_feet).ravel()
        data.qpos[7:25] = q0
        data.ctrl[:] = q0
    mujoco.mj_forward(model, data)
    return model, data
