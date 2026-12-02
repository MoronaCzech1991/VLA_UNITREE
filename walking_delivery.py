"""Simulated factory delivery with Unitree's recurrent G1 leg policy."""

import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from teacher import (
    COLORS,
    DISPATCH_XY,
    ENGLISH_COLORS,
    HALF_BOX,
    INPUT_Z,
    OUTPUT_Z,
    approach,
    arm,
    boxes,
    finger_pose,
    image,
    observation,
    reset,
)

LEGS = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]
STAND = np.tile([-0.1, 0, 0, 0.3, -0.2, 0], 2)
WEIGHTS = Path(__file__).parent / "policies" / "unitree_g1" / "motion.pt"


def configure_leg_servos(root):
    default = root.find("./default/default[@class='g1']/position")
    ratio = default.attrib.pop("dampratio")
    for servo in root.findall("./actuator/position"):
        if servo.get("name") not in LEGS:
            servo.set("dampratio", ratio)
    for name, kp, kd in zip(LEGS, [100, 100, 100, 150, 40, 40] * 2, [2, 2, 2, 4, 2, 2] * 2):
        servo = root.find(f"./actuator/position[@name='{name}']")
        servo.attrib.update(kp=str(kp), kv=str(kd))


class Walker:
    def __init__(self, model, data, device):
        import torch

        self.torch = torch
        if device == "cpu":
            torch.set_num_threads(1)
        self.policy = torch.jit.load(str(WEIGHTS), map_location=device).eval()
        self.device = device
        self.data = data
        legs = [model.joint(name).id for name in LEGS]
        self.q = model.jnt_qposadr[legs]
        self.v = model.jnt_dofadr[legs]
        self.act = [model.actuator(name).id for name in LEGS]
        self.last = np.zeros(12)
        self.pelvis = model.body("pelvis").id

    def reset(self):
        self.policy.reset_memory()
        self.last.fill(0)
        self.data.qpos[self.q] = STAND
        self.data.ctrl[self.act] = STAND

    def drive(self, goal, heading):
        d = self.data
        rot = d.xmat[self.pelvis].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        delta = np.asarray(goal) - d.qpos[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]])
        angle = math.remainder(heading - yaw, 2 * math.pi)
        command = np.clip(
            [1.7 * local[0], 1.7 * local[1], 2 * angle], [-0.36, -0.30, -0.85], [0.55, 0.30, 0.85]
        )
        phase = 2 * math.pi * d.time / 0.8
        obs = np.r_[
            d.qvel[3:6] * 0.25,
            -rot[2],
            command * [2, 2, 0.25],
            d.qpos[self.q] - STAND,
            d.qvel[self.v] * 0.05,
            self.last,
            math.sin(phase),
            math.cos(phase),
        ].astype(np.float32)
        with self.torch.inference_mode():
            action = self.policy(self.torch.from_numpy(obs[None]).to(self.device))
        self.last = action[0].cpu().numpy()
        d.ctrl[self.act] = STAND + 0.25 * self.last


def locate_box(model, data, renderer, color):
    """Project the RGB centroid onto the known height of the input worktop."""
    rgb = image(renderer, data)
    height, width = rgb.shape[:2]
    _, u, v = observation(rgb, color)
    camera = model.camera("producao").id
    focal = height / (2 * math.tan(math.radians(model.cam_fovy[camera]) / 2))
    ray = np.array([((u - 0.5) * width + 0.5) / focal, ((0.5 - v) * height - 0.5) / focal, -1.0])
    ray = data.cam_xmat[camera].reshape(3, 3) @ ray
    eye = data.cam_xpos[camera]
    top = eye + ray * ((INPUT_Z + 2 * HALF_BOX[2] - eye[2]) / ray[2])
    return top - [0, 0, HALF_BOX[2]]


class Delivery:
    """The route guides velocity; the leg policy and ground contacts move the base."""

    def __init__(self, model, data, walker, physics, viewer, color):
        self.model, self.data, self.walker = model, data, walker
        self.physics, self.viewer = physics, viewer
        self.color = color
        self.box = boxes(model)[color]
        self.velocity = model.joint(f"caixa_{color}").dofadr.item()
        self.goal = np.array([0.0, 0.0])
        self.heading = 0.0
        self.hand = None
        self.held = False
        self.ik = mj.MjData(model)

    def set_stage(self, label):
        self.viewer.stage = label
        print(f"  {label}", flush=True)

    def bind_hand(self, side):
        m = self.model
        self.hand = m.site(f"hand_{side}").id
        self.arm = arm(m, side)[1:]  # Keep the torso aligned with the walking direction.
        self.actuators = [m.actuator(m.joint(j).name).id for j in self.arm]
        self.arm_q = m.jnt_qposadr[self.arm]
        fingers, self.closed = finger_pose(m, side)
        servo_by_q = {
            m.jnt_qposadr[joint]: actuator for actuator, joint in enumerate(m.actuator_trnid[:, 0])
        }
        self.finger_act = [servo_by_q[address] for address in fingers]

    def tick(self, hand_target=None, grip=None):
        if not self.viewer.is_running():
            return False
        start = time.monotonic()
        m, d = self.model, self.data
        self.walker.drive(self.goal, self.heading)
        if hand_target is not None:
            self.ik.qpos[:] = d.qpos
            approach(m, self.ik, self.hand, self.arm, hand_target)
            current = d.ctrl[self.actuators]
            d.ctrl[self.actuators] = current + np.clip(
                self.ik.qpos[self.arm_q] - current, -0.09, 0.09
            )
        if grip is not None:
            d.ctrl[self.finger_act] = grip * self.closed
        self.physics.step()
        mj.mj_forward(m, d)
        if self.held:
            d.qpos[self.box : self.box + 3] = d.site_xpos[self.hand] + self.attachment
            d.qvel[self.velocity : self.velocity + 6] = 0
            mj.mj_forward(m, d)
        if (
            not np.isfinite(d.qpos).all()
            or d.qpos[2] < 0.50
            or d.xmat[self.walker.pelvis, 8] < 0.55
        ):
            raise RuntimeError(f"G1 lost balance during {self.viewer.stage}.")
        self.viewer.sync()
        time.sleep(max(0.0, 0.02 - (time.monotonic() - start)))
        return True

    def navigate(self, label, xy, heading):
        self.set_stage(label)
        self.goal = np.asarray(xy)
        self.heading = heading
        settled = 0
        for _ in range(1000):
            if not self.tick():
                return False
            d = self.data
            rot = d.xmat[self.walker.pelvis].reshape(3, 3)
            yaw = math.atan2(rot[1, 0], rot[0, 0])
            aligned = abs(math.remainder(heading - yaw, 2 * math.pi)) < 0.12
            close = np.linalg.norm(d.qpos[:2] - self.goal) < 0.105
            settled = settled + 1 if aligned and close else 0
            if settled >= 24:
                return True
        raise RuntimeError(f"G1 could not reach {xy} during {label}.")

    def reach(self, stage, target, ticks, grip):
        self.set_stage(stage)
        start = self.data.site_xpos[self.hand].copy()
        initial = self.data.ctrl[self.finger_act[0]] / self.closed[0]
        for fraction in np.linspace(1 / ticks, 1, ticks):
            t = fraction**2 * (3 - 2 * fraction)
            if not self.tick(start + t * (target - start), initial + t * (grip - initial)):
                return False
        return True

    def execute(self, renderer):
        if not self.navigate("Walk to pickup", (0, 0), 0):
            return False
        box = locate_box(self.model, self.data, renderer, self.color)
        self.bind_hand("left" if box[1] > 0 else "right")
        above = np.array([0.0, 0.0, 0.07])
        pickup = box
        if not (
            self.reach("Approach box", pickup + above, 35, 0)
            and self.reach("Align and close fingers", pickup, 55, 1)
        ):
            return False
        self.attachment = (
            self.data.qpos[self.box : self.box + 3].copy() - self.data.site_xpos[self.hand]
        )
        if np.linalg.norm(self.attachment) > 0.052:
            raise RuntimeError("The gripper missed the selected box.")
        self.held = True
        if not self.reach("Lift from pickup", pickup + above, 34, 1):
            return False
        # Bring the box close to the torso and hold this arm pose throughout the turn.
        carry = self.data.qpos[:3] + [0.23, 0.20 if box[1] > 0 else -0.20, 0.30]
        if not self.reach("Secure box for transport", carry, 32, 1):
            return False
        if not self.navigate("Clear the pickup bench", (-0.41, 0), 0):
            return False
        if not self.navigate("Turn toward dispatch", (-0.41, 0), -math.pi / 2):
            return False
        if not self.navigate("Walk with box to dispatch", DISPATCH_XY + [0, 0.34], -math.pi / 2):
            return False
        drop = np.r_[DISPATCH_XY, OUTPUT_Z + HALF_BOX[2] + 0.006] - self.attachment
        if not (
            self.reach("Reach over dispatch bench", drop + above, 40, 1)
            and self.reach("Lower box", drop, 45, 1)
        ):
            return False
        self.held = False
        if not (
            self.reach("Open fingers", drop, 18, 0) and self.reach("Retract", drop + above, 30, 0)
        ):
            return False
        xyz = self.data.qpos[self.box : self.box + 3]
        if (
            np.linalg.norm(xyz[:2] - DISPATCH_XY) > 0.12
            or abs(xyz[2] - OUTPUT_Z - HALF_BOX[2]) > 0.025
        ):
            raise RuntimeError(f"Box missed the dispatch bench: {xyz.round(3)}")
        print(f"SUCCESS: {ENGLISH_COLORS[self.color]} box delivered to {xyz.round(3)}", flush=True)
        return True


def deliver(args, model, data, renderer, robot, physics, viewer, rng):
    walker = Walker(model, data, args.device)
    print(f"Walking policy: Unitree G1 motion.pt on {args.device}", flush=True)
    for episode in range(args.episodes):
        if not viewer.is_running():
            return
        reset(model, data, rng)
        physics.reset_episode()
        data.qpos[0] = -1.55
        walker.reset()
        mj.mj_forward(model, data)
        color = COLORS[episode % len(COLORS)]
        viewer.episode = episode + 1
        viewer.instruction = f"Carry the {ENGLISH_COLORS[color]} box to dispatch."
        if not Delivery(model, data, walker, physics, viewer, color).execute(renderer):
            return
