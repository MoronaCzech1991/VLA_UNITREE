"""Joint servo and grasp interface for the simulated G1."""

import math

import mujoco as mj
import numpy as np

from teacher import HALF_BOX, boxes
from walking_delivery import LEGS, Gripper
from wheel_fitting import RIM_GRIPS, WheelFitting

SIDES = ("left", "right")
BODY = (
    LEGS
    + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
    + [
        f"{side}_{joint}_joint"
        for side in SIDES
        for joint in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
)
NAMES = BODY + ["left_grip", "right_grip"]


class MotorInterface:
    """29 absolute joint targets and two continuous finger-closure targets, in simulator order."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.names = NAMES
        ids = [model.joint(n).id for n in BODY]
        self.q = model.jnt_qposadr[ids]
        self.limits = model.jnt_range[ids]
        self.act = np.array([model.actuator(n).id for n in BODY])
        self.hands = {s: Gripper(model, s) for s in SIDES}
        self.finger_q = [
            model.jnt_qposadr[model.actuator_trnid[h.fingers[0], 0]] for h in self.hands.values()
        ]
        self.wheel = WheelFitting(model, data, self.hands)
        self.held = {}
        self.boxes = boxes(model)
        self.couplers = {(side, name): model.equality(f"grasp_{side}_{name}").id
                         for side in SIDES for name in self.boxes}

    def grips(self):
        return [self.data.ctrl[h.fingers[0]] / h.closed[0] for h in self.hands.values()]

    def state(self):
        measured = [
            self.data.qpos[q] / hand.closed[0]
            for q, hand in zip(self.finger_q, self.hands.values())
        ]
        return np.asarray([*self.data.qpos[self.q], *measured], np.float32)

    def targets(self):
        return np.asarray([*self.data.ctrl[self.act], *self.grips()], np.float32)

    def apply(self, action, physics):
        d = self.data
        a = np.asarray(action)
        if a.shape != (31,) or not np.isfinite(a).all():
            raise ValueError("Expected 31 finite motor targets from SmolVLA.")
        d.ctrl[self.act] = np.clip(a[:29], self.limits[:, 0], self.limits[:, 1])
        grip = np.clip(a[-2:], 0, 1)
        for hand, value in zip(self.hands.values(), grip):
            d.ctrl[hand.fingers] = value * hand.closed
        # Passive, geometry-gated simulated couplers. The policy controls each hand.
        if self.wheel.carried:
            # The simulated retainer engages when the rim seats on the hub. Contact
            # can precede finger opening, especially when balancing under the load.
            seated = (np.linalg.norm(self.wheel.pose[:3] - self.wheel.hub) < 0.035
                      and abs(self.wheel.pose[3]) > math.cos(0.115 / 2))
            if seated:
                d.eq_active[self.wheel.fastener] = True
            if seated or min(grip) < 0.45:
                self.wheel.carried = False
        elif not self.held and not d.eq_active[self.wheel.fastener] and min(grip) > 0.65:
            rim = self.wheel.pose[:3] + RIM_GRIPS
            if np.linalg.norm(d.site_xpos[self.wheel.sites] - rim, axis=1).max() < 0.052:
                self.wheel.grasp()
        for (side, hand), value in zip(self.hands.items(), grip):
            if value < 0.45 and side in self.held:
                name = self.held.pop(side)
                d.eq_active[self.couplers[side, name]] = False
            if value > 0.65 and side not in self.held and not self.wheel.carried:
                palm = d.site_xpos[hand.site]
                for name, q in self.boxes.items():
                    body = self.model.body(name).id
                    local = d.xmat[body].reshape(3, 3).T @ (palm - d.qpos[q : q + 3])
                    gap = np.linalg.norm(np.maximum(np.abs(local) - HALF_BOX, 0.0))
                    if gap < 0.014 and name not in self.held.values():
                        self.held[side] = name
                        d.eq_active[self.couplers[side, name]] = True
                        break
        physics.step()
        mj.mj_forward(self.model, d)
        if self.wheel.carried:
            self.wheel.follow_hands()
            mj.mj_forward(self.model, d)
