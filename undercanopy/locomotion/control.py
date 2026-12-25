"""Controllers. All take a velocity command in the chassis frame.

The rovers set wheel speeds and angles and the hexapod plays a fixed tripod gait
through inverse kinematics, with no terrain feedback. ``HexapodTouchController`` is
the exception: it reads a switch in each foot and the body's tilt. The go-to-point
rule in ``navigate`` reads the simulator's true pose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .models import HexapodParams, RoverParams, SteerRoverParams, leg_ik


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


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
    max_joint_rate: float = 4.5  # how fast a joint target may move [rad/s]; below the servo limit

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


@dataclass(frozen=True)
class SteerDriveParams:
    max_speed: float = 0.5  # [m/s]
    max_yaw_rate: float = 1.0  # [rad/s]
    max_steer_rate: float = 3.0  # how fast a wheel is asked to turn about its kingpin [rad/s]
    drive_within: float = 0.35  # a wheel drives only this close to its heading [rad]
    flip_beyond: float = 1.9  # reverse a wheel rather than turn it further than this [rad]

    def describe(self) -> dict:
        return asdict(self)


class SteerRoverController:
    """Four independently steered and driven wheels.

    The chassis is a rigid body, so the ground speed it needs at a wheel at
    (x, y) is (vx - w y, vy + w x). Each wheel is pointed along that vector and
    spun at its length. Pointing the wheel the opposite way and spinning it
    backwards is the same motion. A wheel keeps its present sense of rotation
    until the heading leaves its steering range or asks for a long turn, and
    only then reverses, so a heading that wobbles does not make it flip back
    and forth. A wheel does not drive until it is close to its heading, so it
    never pushes the wrong way.
    """

    holonomic = True

    def __init__(self, robot: SteerRoverParams, drive: SteerDriveParams | None = None):
        self.robot, self.drive = robot, drive or SteerDriveParams()
        self.max_speed, self.max_yaw_rate = self.drive.max_speed, self.drive.max_yaw_rate
        self.angle = np.zeros(4)  # commanded steering angles
        self.target = np.zeros(4)
        self.sign = np.ones(4)

    def step(self, command: np.ndarray, dt: float) -> np.ndarray:
        """command = (vx, vy, yaw rate). Returns four wheel speeds, then four steering angles."""
        vx, vy, w = command
        xy = self.robot.wheel_xy
        v = np.column_stack([vx - w * xy[:, 1], vy + w * xy[:, 0]])
        speed = np.linalg.norm(v, axis=1)
        for i in np.flatnonzero(speed > 1e-3):
            a = float(np.arctan2(v[i, 1], v[i, 0]))
            keep = a if self.sign[i] > 0 else wrap(a + np.pi)
            other = wrap(keep + np.pi)
            # Reverse only if the other way is within the steering range. Otherwise a
            # heading whose one way is out of range and whose other is a long turn
            # would make the wheel change its mind every step and never drive.
            if abs(keep) > self.robot.steer_range or (
                    abs(keep - self.angle[i]) > self.drive.flip_beyond
                    and abs(other) <= self.robot.steer_range):
                keep, self.sign[i] = other, -self.sign[i]
            self.target[i] = keep
        reach = self.drive.max_steer_rate * dt
        self.angle += np.clip(self.target - self.angle, -reach, reach)
        error = np.abs(self.target - self.angle)
        aligned = np.where(error < self.drive.drive_within, np.cos(error), 0.0)
        wheel = np.where(speed > 1e-3, self.sign * speed * aligned / self.robot.wheel_radius, 0.0)
        limit = self.robot.max_wheel_speed
        return np.concatenate([np.clip(wheel, -limit, limit), self.angle])


class HexapodController:
    holonomic = True

    def __init__(self, robot: HexapodParams, gait: GaitParams | None = None):
        self.robot, self.gait = robot, gait or GaitParams()
        self.max_speed, self.max_yaw_rate = self.gait.max_speed, self.gait.max_yaw_rate
        self.phase = 0.0
        self.command = np.zeros(3)
        self.neutral = robot.neutral_feet
        self.leg_phase = np.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.5])  # alternating tripods
        self.joints = leg_ik(robot, self.neutral).ravel()  # the targets last sent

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
        wanted = leg_ik(self.robot, self.foot_targets()).ravel()
        # A servo follows a target only so fast. Asking for more would let the
        # simulated one, which has no speed limit of its own, move impossibly.
        reach = self.gait.max_joint_rate * dt
        self.joints = self.joints + np.clip(wanted - self.joints, -reach, reach)
        return self.joints.copy()


@dataclass(frozen=True)
class TouchGaitParams(GaitParams):
    """The tripod gait with a contact switch in each foot and the body's tilt."""

    step_height: float = 0.10  # foot lift above the highest ground any foot stands on [m]
    lift_frac: float = 0.6  # share of the swing spent lifting; the rest is coming down
    descend_rate: float = 0.7  # how fast a foot comes down looking for the ground [m/s]
    search_depth: float = 0.12  # how far below its flat-ground height a foot may reach [m]
    reach_rate: float = 0.25  # how fast a standing foot that lost the ground reaches for it [m/s]
    max_raise: float = 0.15  # how far above it a foot may stand [m]
    level_gain: float = 1.5  # how fast the body is levelled [1/s]
    max_level: float = 0.08  # most that levelling may move a foot [m]
    height_gain: float = 3.0  # how fast the body returns to its height over its feet [1/s]
    wait_for_ground: float = 0.3  # longest the gait waits for landing feet to touch [s]


class HexapodTouchController(HexapodController):
    """The same tripod gait, with three reflexes that use the ground.

    A swinging foot comes down until its switch closes, and stays at that
    height while it stands. A standing foot whose switch opens reaches down
    until it closes again. The body is levelled by a plane of foot heights that
    grows against the measured tilt. Nothing is learnt.
    """

    def __init__(self, robot: HexapodParams, gait: TouchGaitParams | None = None):
        super().__init__(robot, gait or TouchGaitParams())
        self.z = np.zeros(6)  # each foot's height above its flat-ground height
        self.swinging = np.zeros(6, dtype=bool)
        self.lift_from, self.top = np.zeros(6), np.zeros(6)
        self.plane = np.zeros(2)  # levelling: foot height per metre along x and y
        self.contact = np.ones(6, dtype=bool)
        self.lean = np.zeros(2)  # height gained per metre along the body's x and y
        self.dt, self.waited = 0.01, 0.0

    def sense(self, contact: np.ndarray, lean: np.ndarray) -> None:
        """Foot switches (6 booleans) and the body's lean, read before each step."""
        self.contact, self.lean = np.asarray(contact, dtype=bool), np.asarray(lean, dtype=float)

    def foot_targets(self) -> np.ndarray:
        g, dt = self.gait, self.dt
        vx, vy, w = self.command
        n = self.neutral
        stride = np.column_stack([vx - w * n[:, 1], vy + w * n[:, 0]]) * g.period / 2
        moving = np.linalg.norm(stride, axis=1).max() > 0.002
        ph = (self.phase + self.leg_phase) % 1.0
        stance = (ph < 0.5) | ~moving  # standing still, every foot stands
        u = np.where(ph < 0.5, ph / 0.5, (ph - 0.5) / 0.5)
        feet = n.copy()
        feet[:, :2] += stride * np.where(ph < 0.5, 0.5 - u, -0.5 + u)[:, None]

        down = g.descend_rate * dt
        for i in range(6):
            if stance[i]:
                self.swinging[i] = False
                if not self.contact[i]:
                    self.z[i] -= g.reach_rate * dt  # reach for the ground
                continue
            if not self.swinging[i]:
                self.swinging[i] = True
                self.lift_from[i] = self.z[i]
                ground = self.z[stance & self.contact]
                self.top[i] = max(ground.max() if ground.size else 0.0, self.z[i], 0.0) + g.step_height
            if u[i] < g.lift_frac:
                s = (1 - np.cos(np.pi * u[i] / g.lift_frac)) / 2
                self.z[i] = self.lift_from[i] + (self.top[i] - self.lift_from[i]) * s
            elif not self.contact[i]:
                self.z[i] -= down
        standing = stance & self.contact
        if standing.sum() >= 3:
            # A corner that is high has its foot raised towards the body, which lowers it.
            self.plane += g.level_gain * dt * self.lean
            reach = np.abs(n[:, :2]).max(axis=0)
            self.plane = np.clip(self.plane, -g.max_level / reach, g.max_level / reach)
        # Bring the body back to its height over the feet it stands on. With few feet
        # down, the feet meant to stand count too, or reaching legs would lift the
        # body onto stilts.
        over = standing if standing.sum() >= 3 else stance
        self.z -= g.height_gain * dt * self.z[over].mean()
        self.z = np.clip(self.z, -g.search_depth, g.max_raise + g.step_height)
        feet[:, 2] = np.minimum(n[:, 2] + self.z + n[:, :2] @ self.plane, -0.03)
        return feet

    def step(self, command: np.ndarray, dt: float) -> np.ndarray:
        self.dt = dt
        # The gait clock stops just before the tripods change over until the landing feet
        # have touched, so the standing feet are not lifted off with nothing under the others.
        ph = (self.phase + self.leg_phase) % 1.0
        landing = self.swinging & (ph > 0.97)
        if landing.any() and not self.contact[landing].all() and self.waited < self.gait.wait_for_ground:
            self.waited += dt
            self.phase -= dt / self.gait.period  # undone by the step below
        elif not landing.any():
            self.waited = 0.0
        return super().step(command, dt)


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
