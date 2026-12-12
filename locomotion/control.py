"""Controllers. Both take a velocity command in the chassis frame.

Neither uses terrain feedback: the rover sets wheel speeds, the hexapod plays a
fixed tripod gait through inverse kinematics. Only the go-to-point rule in
``navigate`` reads the robot pose, and it reads the simulator's true pose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .models import HexapodParams, RoverParams, leg_ik


@dataclass(frozen=True)
class NavParams:
    slow_radius: float = 0.25  # speed ramps down linearly inside this distance [m]
    min_speed_frac: float = 0.15  # floor of that ramp, so the robot does not stall short
    yaw_gain: float = 2.0  # [1/s]
    turn_in_place_above: float = 0.5  # rover: heading error that stops forward motion [rad]

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GaitParams:
    period: float = 0.8  # full tripod cycle [s]
    max_speed: float = 0.25  # [m/s]
    max_yaw_rate: float = 0.5  # [rad/s]
    step_height: float = 0.10  # foot lift at mid swing [m]
    command_tau: float = 0.15  # low-pass on the velocity command [s]

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DriveParams:
    max_speed: float = 0.5  # [m/s]
    max_yaw_rate: float = 1.0  # [rad/s]
    skid_factor: float = 1.6  # effective track / geometric track when skid steering

    def describe(self) -> dict:
        return asdict(self)


class RoverController:
    holonomic = False

    def __init__(self, robot: RoverParams, drive: DriveParams | None = None):
        self.robot, self.drive = robot, drive or DriveParams()
        self.max_speed, self.max_yaw_rate = self.drive.max_speed, self.drive.max_yaw_rate

    def step(self, command: np.ndarray, dt: float) -> np.ndarray:
        """command = (vx, vy, yaw rate); vy is ignored. Returns wheel speeds in actuator order: fl, rl, fr, rr."""
        v, w = command[0], command[2]
        half = self.drive.skid_factor * self.robot.track / 2
        left, right = (v - w * half) / self.robot.wheel_radius, (v + w * half) / self.robot.wheel_radius
        return np.array([left, left, right, right])


class HexapodController:
    holonomic = True

    def __init__(self, robot: HexapodParams, gait: GaitParams | None = None):
        self.robot, self.gait = robot, gait or GaitParams()
        self.max_speed, self.max_yaw_rate = self.gait.max_speed, self.gait.max_yaw_rate
        self.phase = 0.0
        self.command = np.zeros(3)
        self.neutral = robot.neutral_feet
        self.leg_phase = np.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.5])  # alternating tripods

    def foot_targets(self) -> np.ndarray:
        """(6, 3) foot centres in the chassis frame for the current phase and command."""
        g = self.gait
        vx, vy, w = self.command
        n = self.neutral
        # Velocity of the ground under each foot, seen from the chassis, is minus
        # the chassis velocity at that foot. A stance lasts half a period.
        stride = np.column_stack([vx - w * n[:, 1], vy + w * n[:, 0]]) * g.period / 2
        moving = min(1.0, np.linalg.norm(stride, axis=1).max() / 0.01)
        feet = n.copy()
        ph = (self.phase + self.leg_phase) % 1.0
        stance = ph < 0.5
        u = np.where(stance, ph / 0.5, (ph - 0.5) / 0.5)
        along = np.where(stance, 0.5 - u, -0.5 + u)
        feet[:, :2] += stride * along[:, None]
        feet[:, 2] += np.where(stance, 0.0, moving * g.step_height * np.sin(np.pi * u))
        return feet

    def step(self, command: np.ndarray, dt: float) -> np.ndarray:
        """Returns the 18 joint position targets, leg by leg (coxa, femur, tibia)."""
        self.command += (np.asarray(command) - self.command) * min(1.0, dt / self.gait.command_tau)
        self.phase = (self.phase + dt / self.gait.period) % 1.0
        return leg_ik(self.robot, self.foot_targets()).ravel()


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def navigate(controller, nav: NavParams, xy: np.ndarray, yaw: float, target: np.ndarray,
             hold_yaw: float) -> np.ndarray:
    """Chassis-frame velocity command that moves the camera towards ``target``.

    A holonomic robot walks straight at the target while holding ``hold_yaw``.
    A non-holonomic one turns to face the target, then drives at it.
    """
    delta = target - xy
    dist = float(np.linalg.norm(delta))
    speed = controller.max_speed * max(nav.min_speed_frac, min(1.0, dist / nav.slow_radius))
    wmax = controller.max_yaw_rate
    if controller.holonomic:
        c, s = np.cos(yaw), np.sin(yaw)
        direction = np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]]) / max(dist, 1e-9)
        w = np.clip(nav.yaw_gain * wrap(hold_yaw - yaw), -wmax, wmax)
        return np.array([speed * direction[0], speed * direction[1], w])
    err = wrap(np.arctan2(delta[1], delta[0]) - yaw)
    w = np.clip(nav.yaw_gain * err, -wmax, wmax)
    v = 0.0 if abs(err) > nav.turn_in_place_above else speed * np.cos(err)
    return np.array([v, 0.0, w])
