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
    kind: str = "flat"  # "flat", "ridged" or "hose"
    half_extent: float = 3.5  # the ground is a square of this half side [m]
    friction: float = 1.0  # sliding friction coefficient of every contact
    trunk_radius: float = 0.08
    trunk_height: float = 0.5
    # ridged: parallel sinusoidal ridges
    ridge_height: float = 0.10  # trough to crest [m]
    ridge_wavelength: float = 0.8  # crest to crest [m]
    ridge_cell: float = 0.02  # height-field resolution [m]
    # hose: a fixed rigid cylinder lying on flat ground
    hose_radius: float = 0.008
    hose_offset_range: tuple[float, float] = (0.3, 1.4)  # distance from the trunk axis [m]

    def __post_init__(self) -> None:
        if self.kind not in ("flat", "ridged", "hose"):
            raise ValueError("terrain kind must be 'flat', 'ridged' or 'hose'")

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Terrain:
    params: TerrainParams
    direction: float = 0.0  # ridged: direction across the ridges; hose: its normal [rad]
    offset: float = 0.0  # ridged: phase shift [m]; hose: distance from the trunk axis [m]

    def height(self, x, y):
        """Ground height at world (x, y). The hose is not part of it."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        p = self.params
        if p.kind != "ridged":
            return np.zeros(np.broadcast(x, y).shape)
        d = x * np.cos(self.direction) + y * np.sin(self.direction) + self.offset
        return p.ridge_height / 2 * (1 + np.cos(2 * np.pi * d / p.ridge_wavelength))

    def describe(self) -> dict:
        return {**self.params.describe(), "direction": self.direction, "offset": self.offset}


def sample_terrain(params: TerrainParams, seed: int) -> Terrain:
    """Draw the direction and offset of the ridges or of the hose. Flat has none."""
    rng = np.random.default_rng(seed)
    direction = float(rng.uniform(0, np.pi))
    if params.kind == "ridged":
        return Terrain(params, direction, float(rng.uniform(0, params.ridge_wavelength)))
    if params.kind == "hose":
        return Terrain(params, direction, float(rng.uniform(*params.hose_offset_range)))
    return Terrain(params)


def _terrain_xml(terrain: Terrain) -> tuple[str, str]:
    """(asset xml, worldbody xml) for the ground, the trunk and the hose."""
    p = terrain.params
    e = p.half_extent
    asset, world = "", ""
    if p.kind == "ridged":
        n = int(round(2 * e / p.ridge_cell)) + 1
        asset = (f'<hfield name="ground" nrow="{n}" ncol="{n}" '
                 f'size="{e} {e} {p.ridge_height} 0.1"/>')
        world += '<geom name="ground" type="hfield" hfield="ground" class="world" material="soil"/>'
    else:
        world += f'<geom name="ground" type="plane" size="{e} {e} 0.1" class="world" material="soil"/>'
    world += (f'<geom name="trunk" type="cylinder" class="world" rgba="0.4 0.26 0.13 1" '
              f'fromto="0 0 0 0 0 {p.trunk_height}" size="{p.trunk_radius}"/>')
    if p.kind == "hose":
        c, s = np.cos(terrain.direction), np.sin(terrain.direction)
        mid = terrain.offset * np.array([c, s])
        half = e * np.array([-s, c])
        a, b = mid - half, mid + half
        z = p.hose_radius
        world += (f'<geom name="hose" type="cylinder" class="world" rgba="0.1 0.1 0.1 1" '
                  f'fromto="{a[0]} {a[1]} {z} {b[0]} {b[1]} {z}" size="{p.hose_radius}"/>')
    return asset, world


def _fill_hfield(model: mujoco.MjModel, terrain: Terrain) -> None:
    p = terrain.params
    n = model.hfield_nrow[0]
    ticks = np.linspace(-p.half_extent, p.half_extent, n)
    xx, yy = np.meshgrid(ticks, ticks)  # row index runs along y, column along x
    model.hfield_data[:] = (terrain.height(xx, yy) / p.ridge_height).astype(np.float32).ravel()


# --------------------------------------------------------------------------- rover


@dataclass(frozen=True)
class RoverParams:
    total_mass: float = 12.0
    chassis_half: tuple[float, float, float] = (0.25, 0.14, 0.05)
    wheel_radius: float = 0.10
    wheel_half_width: float = 0.03  # wheels are ellipsoids: a tyre with a rounded profile
    wheel_mass: float = 0.75
    wheelbase: float = 0.30  # front axle to rear axle; short against the track so it can skid-turn
    track: float = 0.44  # left wheel centres to right wheel centres
    axle_drop: float = 0.03  # axles below the chassis centre
    camera_height: float = 0.30  # above flat ground
    max_wheel_speed: float = 5.0  # rad/s (0.5 m/s)
    max_wheel_torque: float = 12.0  # N m
    wheel_kv: float = 20.0  # velocity servo gain

    kind: str = field(default="rover", init=False)

    @property
    def rest_height(self) -> float:
        """Chassis centre above flat ground."""
        return self.wheel_radius + self.axle_drop

    @property
    def half_width(self) -> float:
        return self.track / 2 + self.wheel_half_width

    def describe(self) -> dict:
        return asdict(self)


def _rover_xml(p: RoverParams, start: np.ndarray, yaw: float) -> tuple[str, str]:
    hx, hy, hz = p.chassis_half
    chassis_mass = p.total_mass - 4 * p.wheel_mass - 0.2
    cam_z = p.camera_height - p.rest_height
    body = (f'<body name="chassis" pos="{start[0]} {start[1]} {start[2]}" euler="0 0 {yaw}">'
            f'<freejoint name="root"/>'
            f'<geom type="box" size="{hx} {hy} {hz}" mass="{chassis_mass}" class="robot" '
            f'rgba="0.85 0.45 0.1 1"/>'
            f'<geom type="cylinder" fromto="0 0 {hz} 0 0 {cam_z}" size="0.012" mass="0.1" '
            f'class="robot"/>'
            f'<body name="camera" pos="0 0 {cam_z}">'
            f'<geom type="box" size="0.02 0.02 0.01" mass="0.1" class="robot" rgba="0 0 0 1"/>'
            f'<camera name="up" pos="0 0 0.012" xyaxes="1 0 0 0 -1 0" fovy="40"/>'
            f'</body>')
    actuators = ""
    for name, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)):
        x, y = sx * p.wheelbase / 2, sy * p.track / 2
        w = p.wheel_half_width
        body += (f'<body name="wheel_{name}" pos="{x} {y} {-p.axle_drop}">'
                 f'<joint name="wheel_{name}" type="hinge" axis="0 1 0" armature="0.005"/>'
                 f'<geom type="ellipsoid" size="{p.wheel_radius} {w} {p.wheel_radius}" '
                 f'mass="{p.wheel_mass}" class="robot" rgba="0.15 0.15 0.15 1"/>'
                 f'</body>')
        actuators += (f'<velocity name="wheel_{name}" joint="wheel_{name}" kv="{p.wheel_kv}" '
                      f'ctrlrange="{-p.max_wheel_speed} {p.max_wheel_speed}" '
                      f'forcerange="{-p.max_wheel_torque} {p.max_wheel_torque}"/>')
    return body + "</body>", actuators


# --------------------------------------------------------------------------- hexapod


@dataclass(frozen=True)
class HexapodParams:
    total_mass: float = 12.0
    body_half: tuple[float, float, float] = (0.22, 0.12, 0.04)
    coxa: float = 0.06  # coxa axis to femur axis
    femur: float = 0.18  # femur axis to tibia axis
    tibia: float = 0.30  # tibia axis to foot centre
    foot_radius: float = 0.025
    leg_mass: float = 0.9  # per leg, split equally among its three links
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


def _hexapod_xml(p: HexapodParams, start: np.ndarray, yaw: float) -> tuple[str, str]:
    hx, hy, hz = p.body_half
    body_mass = p.total_mass - 6 * p.leg_mass - 0.2
    cam_z = p.camera_height - p.body_height
    link = p.leg_mass / 3
    body = (f'<body name="chassis" pos="{start[0]} {start[1]} {start[2]}" euler="0 0 {yaw}">'
            f'<freejoint name="root"/>'
            f'<geom type="box" size="{hx} {hy} {hz}" mass="{body_mass}" class="robot" '
            f'rgba="0.1 0.45 0.7 1"/>'
            f'<geom type="cylinder" fromto="0 0 {hz} 0 0 {cam_z}" size="0.012" mass="0.1" '
            f'class="robot"/>'
            f'<body name="camera" pos="0 0 {cam_z}">'
            f'<geom type="box" size="0.02 0.02 0.01" mass="0.1" class="robot" rgba="0 0 0 1"/>'
            f'<camera name="up" pos="0 0 0.012" xyaxes="1 0 0 0 -1 0" fovy="40"/>'
            f'</body>')
    actuators = ""
    for i, (mx, my, myaw) in enumerate(p.mounts):
        def joint(name, axis):
            return (f'<joint name="{name}{i}" type="hinge" axis="{axis}" armature="0.02"/>')
        body += (f'<body name="leg{i}" pos="{mx} {my} 0" euler="0 0 {myaw}">'
                 + joint("coxa", "0 0 1")
                 + f'<geom type="capsule" fromto="0 0 0 {p.coxa} 0 0" size="0.025" mass="{link}" '
                 f'class="robot"/>'
                 f'<body pos="{p.coxa} 0 0">'
                 + joint("femur", "0 1 0")
                 + f'<geom type="capsule" fromto="0 0 0 {p.femur} 0 0" size="0.02" mass="{link}" '
                 f'class="robot"/>'
                 f'<body pos="{p.femur} 0 0">'
                 + joint("tibia", "0 1 0")
                 + f'<geom type="capsule" fromto="0 0 0 {p.tibia} 0 0" size="0.015" mass="{link}" '
                 f'class="robot"/>'
                 f'<geom type="sphere" pos="{p.tibia} 0 0" size="{p.foot_radius}" mass="0.001" '
                 f'class="robot" rgba="0.1 0.1 0.1 1"/>'
                 f'<site name="foot{i}" pos="{p.tibia} 0 0" size="0.005"/>'
                 f'</body></body></body>')
        for name in ("coxa", "femur", "tibia"):
            actuators += (f'<position name="{name}{i}" joint="{name}{i}" kp="{p.joint_kp}" kv="{p.joint_kv}" '
                          f'forcerange="{-p.max_joint_torque} {p.max_joint_torque}"/>')
    return body + "</body>", actuators


# --------------------------------------------------------------------------- assembly


def build(robot, terrain: Terrain, start_xy, yaw: float, timestep: float = 0.002,
          scenery: tuple[str, str] | None = None):
    """Compile robot + terrain. Returns (model, data) with the robot standing at the start.

    ``scenery`` is optional (asset xml, worldbody xml) of things to look at that
    take no part in the physics, such as the tree crown (see scenery.py).
    """
    asset, world = _terrain_xml(terrain)
    z0 = float(terrain.height(*start_xy)) + robot.rest_height + 0.01
    if terrain.params.kind == "ridged":
        z0 = terrain.params.ridge_height + robot.rest_height + 0.01
    start = np.array([start_xy[0], start_xy[1], z0])
    make = _rover_xml if robot.kind == "rover" else _hexapod_xml
    body, actuators = make(robot, start, yaw)
    mu = terrain.params.friction
    extra_asset, extra_world = scenery or ("", "")
    xml = f"""
<mujoco model="{robot.kind}_{terrain.params.kind}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast"/>
  <default>
    <default class="world">
      <geom contype="0" conaffinity="1" friction="{mu} 0.005 0.0001" rgba="0.55 0.45 0.35 1"/>
    </default>
    <default class="robot">
      <geom contype="1" conaffinity="0" friction="{mu} 0.005 0.0001"/>
    </default>
  </default>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
    <map znear="0.005"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.72 0.95" rgb2="0.95 0.97 1" width="256" height="1536"/>
    <texture name="soil" type="2d" builtin="checker" rgb1="0.55 0.45 0.35" rgb2="0.5 0.41 0.32" width="256" height="256"/>
    <material name="soil" texture="soil" texrepeat="14 14" reflectance="0"/>
    {asset}{extra_asset}
  </asset>
  <worldbody>
    <light pos="2 -3 8" dir="-0.2 0.3 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    {world}
    {extra_world}
    {body}
  </worldbody>
  <actuator>{actuators}</actuator>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    if terrain.params.kind == "ridged":
        _fill_hfield(model, terrain)
    data = mujoco.MjData(model)
    if robot.kind == "hexapod":
        q0 = leg_ik(robot, robot.neutral_feet).ravel()
        data.qpos[7:] = q0
        data.ctrl[:] = q0
    mujoco.mj_forward(model, data)
    return model, data
