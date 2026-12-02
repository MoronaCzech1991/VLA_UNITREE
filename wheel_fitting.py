"""Line-side pickup and two-handed wheel fitting for the assembly preview."""

import math

import numpy as np

# Hands approach the outer sidewall from the aisle and pinch the upper rim.
RIM_GRIPS = np.array([[-0.20, -0.097, 0.238], [0.20, -0.097, 0.238]])
FACING_LINE = math.pi / 2


def upright_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def span_angle(points):
    vector = points[1] - points[0]
    return math.atan2(vector[1], vector[0])


class WheelFitting:
    def __init__(self, model, data, hands):
        self.data = data
        self.hands = [hands["left"], hands["right"]]
        self.sites = [hand.site for hand in self.hands]
        joint = model.joint("service_wheel_joint")
        self.pose = data.qpos[joint.qposadr.item() : joint.qposadr.item() + 7]
        self.velocity = data.qvel[joint.dofadr.item() : joint.dofadr.item() + 6]
        self.hub = model.site("front_hub").pos.copy()
        self.fastener = model.equality("wheel_fastener").id
        self.carried = False

    def follow_hands(self):
        # Store the actual hand offsets at pickup. The visible tire stays upright
        # and follows both palms through the turn; it is the same free body throughout.
        palms = self.data.site_xpos[self.sites]
        yaw = span_angle(palms) - self.grip_angle
        self.pose[:3] = palms.mean(axis=0) - upright_rotation(yaw) @ self.local_center
        self.pose[3:] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.velocity[:] = 0

    def reach(self, task, stage, center, ticks, grip, offsets):
        return task.reach_with(stage, list(zip(self.hands, center + offsets)), ticks, grip)

    def lower_arms(self, task, stage):
        task.set_stage(stage)
        for _ in range(50):
            for hand in self.hands:
                ctrl = self.data.ctrl[hand.actuators]
                self.data.ctrl[hand.actuators] = ctrl + np.clip(-ctrl, -0.045, 0.045)
            if not task.tick():
                return False
        return True

    def grasp(self):
        contacts = self.data.site_xpos[self.sites].copy() - self.pose[:3]
        errors = np.linalg.norm(contacts - RIM_GRIPS, axis=1)
        if max(errors) > 0.052:
            raise RuntimeError(f"Missed tire grip. Left/right error in metres: {errors.round(3)}")
        self.grip_angle = span_angle(contacts)
        self.local_center = contacts.mean(axis=0)
        self.carried = True
        return contacts

    def install(self, task):
        floor = self.pose[:3].copy()
        if not self.lower_arms(task, "Stow hands after box delivery"):
            return False
        if not task.navigate("Step back from dispatch", (-0.47, -2.98), -FACING_LINE):
            return False
        if not task.navigate("Turn away from dispatch", (-0.47, -2.98), math.pi):
            return False
        if not task.navigate("Walk to wheel staging", (floor[0], -2.20), math.pi):
            return False
        if not task.navigate("Face the loose wheel", (floor[0], -2.20), FACING_LINE):
            return False
        if not task.navigate("Approach wheel on floor", floor[:2] - [0, 0.34], FACING_LINE):
            return False
        floor = self.pose[:3].copy()
        for hand in self.hands:
            hand.use_rest_pose = True
        if not self.reach(
            task, "Reach for upper rim", floor + [0, -0.045, 0.085], 45, 0, RIM_GRIPS
        ):
            return False
        if not self.reach(task, "Grasp wheel with both hands", floor, 65, 0.82, RIM_GRIPS):
            return False
        contacts = self.grasp()
        if not self.reach(task, "Lift the wheel", floor + [0, 0, 0.40], 60, 0.82, contacts):
            return False

        # Cross the logistics aisle behind the carts. Enter the bay to the
        # left of the inspection-light column, then move sideways to the hub.
        for stage, xy, yaw in (
            ("Clear wheel staging", (floor[0], -2.32), FACING_LINE),
            ("Turn along the aisle", (floor[0], -2.32), 0),
            ("Carry wheel to station 04", (3.67, -2.32), 0),
            ("Face the white car", (3.67, -2.32), FACING_LINE),
            ("Enter wheel-fit bay", (3.67, self.hub[1] - 0.70), FACING_LINE),
            ("Line up with front axle", (self.hub[0], self.hub[1] - 0.70), FACING_LINE),
            ("Stand in front of hub", (self.hub[0], self.hub[1] - 0.34), FACING_LINE),
        ):
            if not task.navigate(stage, xy, yaw):
                return False
        if not self.reach(
            task, "Align rim with front hub", self.hub + [0, -0.16, 0], 50, 0.82, contacts
        ):
            return False
        task.set_stage("Seat wheel on front hub")
        starts = self.data.site_xpos[self.sites].copy()
        for frame in range(125):
            t = min(1.0, (frame + 1) / 55)
            t = t * t * (3 - 2 * t)
            targets = starts + t * (self.hub + contacts - starts)
            if not task.tick([(hand, target, 0.82) for hand, target in zip(self.hands, targets)]):
                return False
            gap = np.linalg.norm(self.pose[:3] - self.hub)
            tilt = 2 * math.acos(min(1.0, abs(self.pose[3])))
            if t > 0.85 and gap < 0.025 and tilt < 0.115:
                break
        else:
            raise RuntimeError(
                f"Wheel missed hub alignment ({gap:.3f} m, {math.degrees(tilt):.1f} degrees)."
            )
        self.data.eq_active[self.fastener] = True
        self.carried = False
        if not self.reach(task, "Fasten wheel and open fingers", self.hub, 35, 0, contacts):
            return False
        if not self.reach(task, "Withdraw hands", self.hub + [0, -0.14, 0.055], 35, 0, contacts):
            return False
        if not task.navigate(
            "Step back from fitted wheel", (self.hub[0] - 0.36, 1.52), FACING_LINE
        ):
            return False
        if not self.lower_arms(task, "Lower hands after fitting"):
            return False
        gap = np.linalg.norm(self.pose[:3] - self.hub)
        if not self.data.eq_active[self.fastener] or gap > 0.006 or abs(self.pose[3]) < 0.999:
            raise RuntimeError(f"Wheel did not stay seated on the hub (gap {gap:.3f} m).")
        print(f"Wheel secured on the white car; hub centre error {1000 * gap:.1f} mm.", flush=True)
        return True
