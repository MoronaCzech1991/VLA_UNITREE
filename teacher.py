"""Language-conditioned visual imitation demo for a fixed-base Unitree G1."""
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


COLORS = ("azul", "marrom")
ENGLISH_COLORS = {"azul": "blue", "marrom": "brown"}
INPUT_Z = 0.94
OUTPUT_Z = 0.92
HALF_BOX = np.array([0.055, 0.043, 0.04])
DESTINATION = np.array([0.43, 0.0, OUTPUT_Z + HALF_BOX[2] + 0.003])
DISPATCH_XY = np.array([-0.40, -3.60])
HAND_OFFSET = np.array([0.0, 0.0, 0.065])


def add(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {
        key: value if isinstance(value, str) else " ".join(map(str, np.atleast_1d(value)))
        for key, value in attributes.items()
    })


def add_workstation_decor(world):
    add(world, "geom", type="plane", size=[4, 4, 0.1], rgba=[0.25, 0.27, 0.29, 1])
    # Keep decor neutral in the policy camera and outside the box transfer area.
    def decor(name, pos, size, rgba):
        add(world, "geom", name=name, type="box", pos=pos, size=size,
            rgba=rgba, contype=0, conaffinity=0)

    decor("rear_wall", [-1.65, 0, 1.25], [0.05, 2.5, 1.25], [0.53, 0.55, 0.57, 1])
    for index, y in enumerate(np.linspace(-2, 2, 5)):
        decor(f"steel_column_{index}", [-1.58, y, 1.25], [0.075, 0.075, 1.25],
              [0.17, 0.21, 0.25, 1])
    for index, y in enumerate((-0.84, 0.84)):
        decor(f"aisle_marking_{index}", [0.35, y, 0.003], [1.3, 0.016, 0.003],
              [0.65, 0.62, 0.36, 1])
        decor(f"pallet_{index}", [-0.85, y, 0.055], [0.31, 0.23, 0.055],
              [0.29, 0.29, 0.28, 1])
        for tier in range(2):
            decor(f"stored_carton_{index}_{tier}", [-0.85, y, 0.24 + tier * 0.26],
                  [0.25, 0.19, 0.13], [0.49, 0.45, 0.39, 1])
    decor("output_bin_label", [0.565, 0, OUTPUT_Z - 0.075], [0.006, 0.065, 0.022],
          [0.81, 0.84, 0.83, 1])


def build(assets, scene="workstation", *, physics_only=False, walking=False, mobile_boxes=False):
    root = ET.parse(assets / "g1_with_hands.xml").getroot()
    from scenes.robot_branding import apply_branding

    apply_branding(root, physics_only)
    compiler = root.find("compiler")
    compiler.set("meshdir", str((assets / compiler.get("meshdir", "assets")).resolve()))
    if physics_only:
        compiler.set("discardvisual", "true")
    root.find("option").set("timestep", "0.002" if walking else "0.005")
    world = root.find("worldbody")
    pelvis = world.find("./body[@name='pelvis']")
    if not walking:
        pelvis.remove(pelvis.find("freejoint"))
    root.remove(root.find("keyframe"))
    # The mobile G1 balances on the original eight Menagerie sole contacts.
    for geom in pelvis.iter("geom"):
        if walking and geom.get("class") == "foot":
            continue
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    if walking:
        from walking_delivery import configure_leg_servos

        configure_leg_servos(root)
        if not physics_only:
            torso = pelvis.find(".//body[@name='torso_link']")
            add(torso, "camera", name="g1_head_rgb", pos=[0.085, 0, 0.41],
                xyaxes=[0, -1, 0, 0.50, 0, 0.8660254], fovy=84)

    for side in ("left", "right"):
        wrist = pelvis.find(f".//body[@name='{side}_wrist_yaw_link']")
        # On the mobile model, target the space between the palm and curled fingers.
        grip_center = [0.13, -0.048 if side == "left" else 0.048, 0]
        add(wrist, "site", name=f"hand_{side}", pos=grip_center if walking else [0.05, 0, 0], size=0.009)
    if physics_only:
        add(world, "geom", type="plane", size=[20, 9, 0.1])
    elif scene == "assembly-line":
        from scenes.assembly_line import add_assembly_line

        add_assembly_line(root)
        add(world, "geom", type="plane", size=[20, 9, 0.1], material="line_floor")
    else:
        add(world, "light", pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.9] * 3)
        add_workstation_decor(world)
    if not physics_only:
        add(world, "camera", name="producao", pos=[0.36, 0, 2.2],
            xyaxes=[0, 1, 0, -1, 0, 0], fovy=40)
    bench_meshes = {}
    for index, (y, z, color, width) in enumerate([
        (-0.28, INPUT_Z, [0.34, 0.37, 0.4, 1], 0.105),
        (0.28, INPUT_Z, [0.34, 0.37, 0.4, 1], 0.105),
        (0, OUTPUT_Z, [0.21, 0.39, 0.27, 1], 0.11),
    ]):
        x = 0.35
        if walking and y == 0:
            x, y = DISPATCH_XY
            width = 0.22
        parent = world
        if mobile_boxes and z == INPUT_Z:
            parent = add(world, "body", name=f"kitting_stand_{index}", mocap="true", pos=[x, y, 0])
            x, y = 0., 0.
        add(parent, "geom", type="box", pos=[x, y, z - 0.025],
            size=[0.14, width, 0.025], rgba=color)
        for leg_x in (x - 0.11, x + 0.11):
            for leg_y in (y - width * 0.8, y + width * 0.8):
                add(parent, "geom", type="box", pos=[leg_x, leg_y, z / 2 - 0.025],
                    size=[0.015, 0.015, z / 2 - 0.025], rgba=[0.31, 0.34, 0.37, 1])
        add(parent, "geom", type="box", pos=[x, y, z * 0.31],
            size=[0.122, width * 0.88, 0.012], rgba=[0.26, 0.28, 0.30, 1])
        if scene == "assembly-line" and not physics_only:
            from scenes.assembly_line import bench_trim
            mesh_name = "bench_trim_" + ("output" if z == OUTPUT_Z else "input")
            if mesh_name not in bench_meshes:
                bench_meshes[mesh_name] = bench_trim(z, width)
                bench_meshes[mesh_name].register(root.find("asset"), mesh_name)
            bench_meshes[mesh_name].place(parent, mesh_name, (x, y, 0))
    for color, rgba in zip(COLORS, ([0.03, 0.23, 0.95, 1], [0.73, 0.31, 0.10, 1])):
        body = add(world, "body", name=color, pos=[0.35, 0, INPUT_Z + HALF_BOX[2]])
        add(body, "freejoint", name=f"caixa_{color}")
        add(body, "geom", type="box", size=HALF_BOX, mass=0.6, rgba=rgba)
        if mobile_boxes and not physics_only:
            # The anodized lid preserves hue under bright inspection lights.
            add(body, "geom", name=f"lid_{color}", type="box",
                pos=[0, 0, HALF_BOX[2]], size=[*HALF_BOX[:2] * 0.96, 0.00025],
                rgba=[*(np.asarray(rgba[:3]) * 0.46), 1], mass=0,
                contype=0, conaffinity=0, group=2)
    if walking:
        from scenes.assembly_line import add_service_wheel
        add_service_wheel(root, physics_only)
        eq = root.find("equality")
        for color in COLORS:
            box = world.find(f"./body[@name='{color}']")
            add(box, "site", name=f"center_{color}", size=0.001, rgba=[0, 0, 0, 0])
            for side in ("left", "right"):
                add(eq, "connect", name=f"grasp_{side}_{color}", site1=f"hand_{side}",
                    site2=f"center_{color}", active="false", solref=[0.035, 1])
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def boxes(model):
    return {color: model.joint(f"caixa_{color}").qposadr.item() for color in COLORS}


def reset(model, data, rng):
    mj.mj_resetData(model, data)
    for (color, address), side in zip(boxes(model).items(), rng.permutation([-1, 1])):
        data.qpos[address:address + 3] = [
            rng.uniform(0.31, 0.39), side * rng.uniform(0.26, 0.30), INPUT_Z + HALF_BOX[2],
        ]
    mj.mj_forward(model, data)


def image(renderer, data):
    renderer.update_scene(data, camera="producao")
    return renderer.render()


def observation(rgb, color):
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    if color == "azul":
        mask = (blue > 105) & (blue > 1.55 * red) & (blue > 1.25 * green)
    else:
        mask = (red > 105) & (red > 1.28 * green) & (red > 1.55 * blue)
    rows, columns = np.nonzero(mask)
    if len(rows) < 15:
        raise RuntimeError(f"The camera could not find the {ENGLISH_COLORS[color]} box.")
    return np.array([1, columns.mean() / rgb.shape[1], rows.mean() / rgb.shape[0]])


def train(model, data, renderer, samples, rng, weights, dataset, viewer):
    features, targets, images, labels = [], [], [], []
    for _ in range(samples):
        if not viewer.is_running():
            return None
        reset(model, data, rng)
        viewer.sync()
        rgb = image(renderer, data)
        time.sleep(0.08)
        for color, address in boxes(model).items():
            features.append(observation(rgb, color))
            targets.append(data.qpos[address:address + 3].copy())
            if dataset:
                images.append(rgb.copy())
                labels.append(f"Pick up the {ENGLISH_COLORS[color]} box and place it on the output bench.")
    policy = np.linalg.lstsq(features, targets, rcond=None)[0]
    if weights is not None:
        weights.parent.mkdir(parents=True, exist_ok=True)
        np.save(weights, policy)
    if dataset:
        np.savez_compressed(dataset, rgb=images, instruction=labels,
                            features=features, grasp_xyz=targets)
    return policy


def arm(model, side):
    names = ["waist_yaw_joint"] + [f"{side}_{joint}_joint" for joint in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw",
    )]
    return [model.joint(name).id for name in names]


def finger_pose(model, side):
    """Return the joint addresses and mirrored flexion targets for the G1 hand."""
    names = ("thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
    flexion = np.array([0.38, 0.82, -0.88, -0.93, -0.88, -0.93])
    if side == "right":
        flexion = -flexion
    joints = [model.joint(f"{side}_hand_{name}_joint").id for name in names]
    return model.jnt_qposadr[joints], flexion


def approach(model, data, site, joints, target):
    jacobian = np.zeros((3, model.nv))
    dofs = model.jnt_dofadr[joints]
    positions = model.jnt_qposadr[joints]
    for _ in range(10):
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        error = target - data.site_xpos[site]
        if np.linalg.norm(error) < 0.002:
            break
        mj.mj_jacSite(model, data, jacobian, None, site)
        jac = jacobian[:, dofs]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.002 * np.eye(3), error)
        limits = model.jnt_range[joints]
        data.qpos[positions] = np.clip(
            data.qpos[positions] + np.clip(delta, -0.085, 0.085), limits[:, 0], limits[:, 1],
        )
    mj.mj_kinematics(model, data)


class Physics:
    def __init__(self, model, data, device, *, dynamics_model=None, walking=False):
        self.model, self.data = model, data
        self.walking = walking
        self.substeps = 10 if walking else 6
        self.gpu = device == "cuda:0"
        if self.gpu:
            import mujoco_warp as mjw
            import warp as wp
            wp.init()
            self.wp = wp
            self.mjw = mjw
            if dynamics_model is None:
                dynamics_model, initial = model, data
            else:
                # The two builds share the same robot, joint order and worktops.
                initial = mj.MjData(dynamics_model)
                initial.qpos[:] = data.qpos
                initial.qvel[:] = data.qvel
                mj.mj_forward(dynamics_model, initial)
            with wp.ScopedDevice(device):
                self.model_gpu = mjw.put_model(dynamics_model)
                # Sole and box contacts can exceed Warp's default 64 constraint rows.
                self.data_gpu = mjw.put_data(dynamics_model, initial, njmax=256 if walking else None)
                mjw.step(self.model_gpu, self.data_gpu)
                wp.synchronize()
                with wp.ScopedCapture() as capture:
                    for _ in range(self.substeps):
                        mjw.step(self.model_gpu, self.data_gpu)
                self.graph = capture.graph
            print(f"Physics: {self.data_gpu.qpos.device}")
        else:
            print("Physics: CPU")

    def reset_episode(self):
        if self.gpu:
            with self.wp.ScopedDevice("cuda:0"):
                self.mjw.reset_data(self.model_gpu, self.data_gpu)
                if self.model.nmocap:
                    self.data_gpu.mocap_pos.assign(self.data.mocap_pos[None].astype(np.float32))

    def step(self):
        m, d = self.model, self.data
        robot_size = m.nq - len(COLORS) * 7
        if not self.walking:
            robot_pose = d.qpos[:robot_size].copy()
        if self.gpu:
            with self.wp.ScopedDevice("cuda:0"):
                self.data_gpu.qpos.assign(d.qpos[None, :].astype(np.float32))
                self.data_gpu.qvel.assign(d.qvel[None, :].astype(np.float32))
                if self.walking:
                    self.data_gpu.ctrl.assign(d.ctrl[None, :].astype(np.float32))
                    self.data_gpu.eq_active.assign(d.eq_active[None, :])
                self.wp.capture_launch(self.graph)
                d.qpos[:] = self.data_gpu.qpos.numpy()[0]
                d.qvel[:] = self.data_gpu.qvel.numpy()[0]
                d.time += self.substeps * m.opt.timestep
        else:
            mj.mj_step(m, d, nstep=self.substeps)
        if not self.walking:
            d.qpos[:robot_size] = robot_pose
            d.qvel[:robot_size] = 0


def run(model, data, renderer, policy, physics, color, viewer, record=None):
    grasp = observation(image(renderer, data), color) @ policy
    side = "left" if grasp[1] > 0 else "right"
    site = model.site(f"hand_{side}").id
    joints = arm(model, side)
    address = boxes(model)[color]
    velocity = model.joint(f"caixa_{color}").dofadr.item()
    print(f"Visual target: {ENGLISH_COLORS[color]} at {grasp.round(3)}; hand: {side}")
    pickup = grasp + HAND_OFFSET
    dropoff = DESTINATION + HAND_OFFSET
    clearance = np.array([0, 0, 0.065])
    # Separate the slow approach and placement from the faster transit.
    waypoints = [
        (pickup + clearance, False, 25),
        (pickup, False, 32),
        (pickup, True, 10),
        (pickup + clearance, True, 32),
        (dropoff + clearance, True, 42),
        (dropoff, True, 38),
        (dropoff, True, 10),
        (dropoff, False, 12),
        (dropoff + clearance, False, 26),
    ]
    fingers, closed_angles = finger_pose(model, side)
    grip = 0.0
    stages = ("Approach", "Align with box", "Close fingers", "Lift", "Carry to output",
              "Lower onto bench", "Settle", "Open fingers", "Retract")
    for index, (goal, carrying, frames) in enumerate(waypoints):
        if hasattr(viewer, "stage"):
            viewer.stage = stages[index]
        start_grip = grip
        start = data.site_xpos[site].copy()
        for fraction in np.linspace(1 / frames, 1, frames):
            if viewer and not viewer.is_running():
                return None
            begin = time.monotonic()
            blend = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
            if record is not None:
                record.observe(model, data, renderer)
            approach(model, data, site, joints, start + blend * (goal - start))
            grip = start_grip + blend * (float(carrying) - start_grip)
            data.qpos[fingers] = grip * closed_angles
            if record is not None:
                record.action(data, side, grip)
            if grip >= 0.65:
                data.qpos[address:address + 3] = data.site_xpos[site] - HAND_OFFSET
                data.qvel[velocity:velocity + 6] = 0
            physics.step()
            if grip >= 0.65:
                data.qpos[address:address + 3] = data.site_xpos[site] - HAND_OFFSET
                data.qvel[velocity:velocity + 6] = 0
            mj.mj_forward(model, data)
            if viewer:
                viewer.sync()
                time.sleep(max(0.0, 0.03 - (time.monotonic() - begin)))
        if index == 1 and np.linalg.norm(data.site_xpos[site] - (data.qpos[address:address + 3] + HAND_OFFSET)) > 0.045:
            print("Failure: the hand did not reach the box.")
            return False

    selected = data.qpos[address:address + 3]
    other = next(a for c, a in boxes(model).items() if c != color)
    success = bool(np.linalg.norm(selected[:2] - DESTINATION[:2]) < 0.065
                   and abs(selected[2] - OUTPUT_Z - HALF_BOX[2]) < 0.025
                   and abs(data.qpos[other + 1]) > 0.18)
    print(f"{'SUCCESS' if success else 'FAILURE'}: {ENGLISH_COLORS[color]} box at {selected.round(3)}")
    return success
