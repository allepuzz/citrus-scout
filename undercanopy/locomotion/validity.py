"""Checks that a simulated run is physically honest, so that its video can be shown.

A run is valid when all of these hold from the first step to the last:

1. nothing pushes the robot from outside: no applied forces, no moved bodies;
2. no motor works outside what it can do: its torque is within its limit and
   falls to nothing at its top speed, so it never drives a joint faster than
   that (the ground can still knock a joint faster for an instant, as it would
   a real one; that peak is reported, not judged);
3. the robot does not sink into the ground by more than a tolerance;
4. the mechanical energy gained is not more than the work the actuators did;
5. every joint of the robot is a hinge with a motor on it, or a declared
   passive hinge, so every motion comes from a joint that exists.

The monitor only reads the simulation. It never changes it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

PASSIVE_JOINTS = ("rocker",)  # free-turning hinges that are part of a design


@dataclass(frozen=True)
class ValidityParams:
    curve_slack: float = 0.01  # torque allowed over the torque-speed line, as a fraction of the limit
    max_penetration: float = 0.010  # robot into ground [m]; contacts are slightly soft
    energy_slack_J: float = 1.0  # numerical slack on the energy balance
    energy_slack_frac: float = 0.02  # and as a fraction of the work done

    def describe(self) -> dict:
        return asdict(self)


def speed_limits(robot) -> np.ndarray:
    """Speed limit of each actuator [rad/s], in actuator order."""
    if robot.kind == "hexapod":
        return np.full(18, robot.max_joint_speed)
    wheels = np.full(4, robot.max_wheel_speed)
    if robot.kind == "steer_rover":
        return np.concatenate([wheels, np.full(4, robot.max_steer_speed)])
    return wheels


def structure_problems(model: mujoco.MjModel) -> list[str]:
    """Check 5: what, if anything, moves the robot without a joint and a motor."""
    chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    problems = []
    if model.nmocap:
        problems.append("the model has bodies moved by hand (mocap)")
    actuated = set(model.actuator_trnid[:, 0].tolist())
    if np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
        problems.append("an actuator does not act on a joint")
    for j in range(model.njnt):
        if model.body_rootid[model.jnt_bodyid[j]] != chassis:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            if model.jnt_bodyid[j] != chassis or j in actuated:
                problems.append(f"free joint {name} is not the plain floating base")
        elif model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            problems.append(f"joint {name} is not a hinge")
        elif j not in actuated and not name.startswith(PASSIVE_JOINTS):
            problems.append(f"hinge {name} has no motor and is not a declared passive joint")
    return problems


class ValidityMonitor:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, robot,
                 params: ValidityParams | None = None):
        self.params = params or ValidityParams()
        self.model = model
        model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        mujoco.mj_forward(model, data)
        chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self.robot_geom = model.body_rootid[model.geom_bodyid] == chassis
        self.act_dof = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self.torque_limit = model.actuator_forcerange[:, 1].copy()
        self.speed_limit = speed_limits(robot)
        self.structure = structure_problems(model)
        self.energy0 = float(data.energy.sum())
        self.work = 0.0
        self.worst_energy_excess = 0.0
        self.peak_torque_frac = 0.0
        self.peak_speed_frac = 0.0
        self.peak_curve_excess = 0.0  # torque over the torque-speed line, as a fraction of the limit
        self.speed_before = data.qvel[self.act_dof].copy()
        self.peak_penetration = 0.0
        self.external = False
        self.saturated_steps = 0
        self.steps = 0

    def step(self, data: mujoco.MjData) -> None:
        """Call after every physics step."""
        p = self.params
        self.steps += 1
        if np.any(data.xfrc_applied) or np.any(data.qfrc_applied):
            self.external = True
        speed = data.qvel[self.act_dof]
        force = data.actuator_force
        torque_frac = float(np.abs(force / self.torque_limit).max())
        self.peak_torque_frac = max(self.peak_torque_frac, torque_frac)
        self.saturated_steps += torque_frac > 0.999
        self.peak_speed_frac = max(self.peak_speed_frac, float(np.abs(speed / self.speed_limit).max()))
        # The torque of this step was decided at the speed the joint had before it.
        before = self.speed_before / self.speed_limit
        along = force * np.sign(before) / self.torque_limit  # torque in the direction of motion
        allowed = np.clip(1.0 - np.abs(before), 0.0, 1.0)
        self.peak_curve_excess = max(self.peak_curve_excess, float((along - allowed).max()))
        self.speed_before = speed.copy()
        if data.ncon:
            geoms = data.contact.geom[: data.ncon]
            ground = self.robot_geom[geoms[:, 0]] != self.robot_geom[geoms[:, 1]]
            if ground.any():
                depth = float(-data.contact.dist[: data.ncon][ground].min())
                self.peak_penetration = max(self.peak_penetration, depth)
        self.work += float(force @ speed) * self.model.opt.timestep
        gained = float(data.energy.sum()) - self.energy0
        slack = p.energy_slack_J + p.energy_slack_frac * abs(self.work)
        self.worst_energy_excess = max(self.worst_energy_excess, gained - self.work - slack)

    def report(self) -> dict:
        p = self.params
        checks = {
            "no_external_force": not self.external,
            "torque_within_limits": self.peak_torque_frac <= 1.0 + 1e-9,
            "motors_inside_torque_speed_line": self.peak_curve_excess <= p.curve_slack,
            "no_deep_penetration": self.peak_penetration <= p.max_penetration,
            "energy_balance": self.worst_energy_excess <= 0.0,
            "every_motion_has_a_joint": not self.structure,
        }
        return {
            "valid": all(checks.values()),
            "checks": checks,
            "peak_torque_frac": self.peak_torque_frac,
            "torque_saturated_time_frac": self.saturated_steps / max(self.steps, 1),
            "peak_speed_frac": self.peak_speed_frac,
            "peak_torque_over_line_frac": self.peak_curve_excess,
            "peak_penetration_m": self.peak_penetration,
            "actuator_work_J": self.work,
            "structure_problems": self.structure,
            "params": p.describe(),
        }
