"""Simulated factory delivery with Unitree's recurrent G1 leg policy."""

import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from teacher import (
    DISPATCH_XY,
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
from wheel_fitting import WheelFitting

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


def expert_velocity(goal, position, speed):
    """Unclipped world-frame velocity used to label demonstration actions."""
    return 1.65 * (goal - position) - 0.58 * speed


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
        self.speed = np.zeros(2)

    def reset(self):
        self.policy.reset_memory()
        self.last.fill(0)
        self.speed.fill(0)
        self.data.qpos[self.q] = STAND
        self.data.ctrl[self.act] = STAND

    def drive(self, goal, heading):
        d = self.data
        rot = d.xmat[self.pelvis].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        # Damp the approach velocity before the feet reach a bench or portal.
        self.speed = 0.85 * self.speed + 0.15 * d.qvel[:2]
        velocity = expert_velocity(np.asarray(goal), d.qpos[:2], self.speed)
        local = np.array([c * velocity[0] + s * velocity[1], -s * velocity[0] + c * velocity[1]])
        angle = math.remainder(heading - yaw, 2 * math.pi)
        command = np.clip(
            [local[0], local[1], 2 * angle], [-0.36, -0.30, -0.85], [0.55, 0.30, 0.85]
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


class Gripper:
    def __init__(self, model, side):
        self.use_rest_pose = False
        self.site = model.site(f"hand_{side}").id
        self.joints = arm(model, side)[1:]
        self.rest_pose = [-0.25, 0.16 if side == "left" else -0.16, 0, 0.9, 0, 0, 0]
        self.actuators = [model.actuator(model.joint(j).name).id for j in self.joints]
        self.q = model.jnt_qposadr[self.joints]
        fingers, self.closed = finger_pose(model, side)
        by_q = {model.jnt_qposadr[j]: a for a, j in enumerate(model.actuator_trnid[:, 0])}
        self.fingers = [by_q[q] for q in fingers]

    def command(self, model, data, ik, position, grip):
        ik.qpos[:] = data.qpos
        # Starting the bimanual solve from the same elbow posture avoids
        # trapping one wrist against its joint limits during the low-to-high lift.
        if self.use_rest_pose:
            ik.qpos[self.q] = self.rest_pose
            for _ in range(3):
                approach(model, ik, self.site, self.joints, position)
                if np.linalg.norm(ik.site_xpos[self.site] - position) < 0.003:
                    break
        else:
            approach(model, ik, self.site, self.joints, position)
        current = data.ctrl[self.actuators]
        data.ctrl[self.actuators] = current + np.clip(ik.qpos[self.q] - current, -0.045, 0.045)
        data.ctrl[self.fingers] = grip * self.closed


class Delivery:
    """The route guides velocity; the leg policy and ground contacts move the base."""

    def __init__(self, model, data, walker, physics, viewer):
        self.model, self.data, self.walker = model, data, walker
        self.physics, self.viewer = physics, viewer
        self.box = boxes(model)["azul"]
        self.velocity = model.joint("caixa_azul").dofadr.item()
        self.hands = {side: Gripper(model, side) for side in ("left", "right")}
        self.wheel = WheelFitting(model, data, self.hands)
        self.goal = np.array([0.0, 0.0])
        self.heading = 0.0
        self.box_hand = None
        self.held = False
        self.realtime = True
        self.motor_observer = None
        self.ik = mj.MjData(model)

    def set_stage(self, label):
        self.viewer.stage = label
        print(f"  {label}", flush=True)

    def tick(self, commands=()):
        if not self.viewer.is_running():
            return False
        start = time.monotonic()
        m, d = self.model, self.data
        self.walker.drive(self.goal, self.heading)
        for hand, target, grip in commands:
            hand.command(m, d, self.ik, target, grip)
        if self.motor_observer is not None:
            self.motor_observer()
        self.physics.step()
        mj.mj_forward(m, d)
        if self.held:
            d.qpos[self.box : self.box + 3] = d.site_xpos[self.box_hand.site] + self.attachment
            d.qvel[self.velocity : self.velocity + 6] = 0
            mj.mj_forward(m, d)
        if self.wheel.carried:
            self.wheel.follow_hands()
            mj.mj_forward(m, d)
        if (
            not np.isfinite(d.qpos).all()
            or d.qpos[2] < 0.50
            or d.xmat[self.walker.pelvis, 8] < 0.55
        ):
            raise RuntimeError(f"G1 lost balance during {self.viewer.stage}.")
        self.viewer.sync()
        if self.realtime:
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
            settled = (
                settled + 1 if aligned and close and np.linalg.norm(self.walker.speed) < 0.16 else 0
            )
            if settled >= 24:
                return True
        raise RuntimeError(f"G1 could not reach {xy} during {label}.")

    def reach_with(self, stage, targets, ticks, grip):
        self.set_stage(stage)
        starts = [
            (
                hand,
                self.data.site_xpos[hand.site].copy(),
                self.data.ctrl[hand.fingers[0]] / hand.closed[0],
                target,
            )
            for hand, target in targets
        ]
        for fraction in np.linspace(1 / ticks, 1, ticks):
            t = fraction**2 * (3 - 2 * fraction)
            commands = [
                (hand, start + t * (target - start), initial + t * (grip - initial))
                for hand, start, initial, target in starts
            ]
            if not self.tick(commands):
                return False
        return True

    def reach(self, stage, target, ticks, grip):
        return self.reach_with(stage, [(self.box_hand, target)], ticks, grip)

    def execute(self, renderer):
        if not self.navigate("Walk to pickup", (0, 0), 0):
            return False
        box = locate_box(self.model, self.data, renderer, "azul")
        self.box_hand = self.hands["left" if box[1] > 0 else "right"]
        above = np.array([0.0, 0.0, 0.07])
        pickup = box
        if not (
            self.reach("Approach box", pickup + above, 35, 0)
            and self.reach("Align and close fingers", pickup, 55, 1)
        ):
            return False
        self.attachment = (
            self.data.qpos[self.box : self.box + 3].copy() - self.data.site_xpos[self.box_hand.site]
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
        print(f"Blue box delivered to {xyz.round(3)}", flush=True)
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
        viewer.episode = episode + 1
        viewer.instruction = "Deliver the blue box, then fit the wheel."
        task = Delivery(model, data, walker, physics, viewer)
        orange = boxes(model)["marrom"]
        orange_start = data.qpos[orange : orange + 3].copy()
        if not task.execute(renderer) or not task.wheel.install(task):
            return
        if np.linalg.norm(data.qpos[orange : orange + 3] - orange_start) > 0.005:
            raise RuntimeError("The orange box moved from its input bench.")
        placed = data.qpos[task.box : task.box + 3]
        if np.linalg.norm(placed - np.r_[DISPATCH_XY, OUTPUT_Z + HALF_BOX[2]]) > 0.12:
            raise RuntimeError("The blue box moved from dispatch during wheel installation.")
        print("SUCCESS: blue box at dispatch, wheel secured, orange box untouched.", flush=True)
