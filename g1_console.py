"""Interactive, simulation-only whole-body VLA loop."""

import queue
import threading
import time

import mujoco as mj
import numpy as np

from box_colors import assign_colors, parse_color
from box_layout import scatter_boxes
from box_vision import WEIGHTS as BOX_WEIGHTS
from box_vision import BoxSearch
from command_policy import HELP, WEIGHTS, CommandPolicy
from command_window import CommandWindow
from g1_motor import MotorInterface
from g1_vla import (
    BASE_ID,
    PROCESSOR_ID,
    WHEEL_APPROACH,
    Encoder,
    WholeBodyPolicy,
    proprio,
)
from head_camera import onboard_rgb, onboard_rgbd
from scenes.assembly_line import WHEEL_START, sample_wheel_xy
from teacher import COLORS, DISPATCH_XY, HALF_BOX, INPUT_Z, OUTPUT_Z, reset
from walking_delivery import STAND
from wheel_vision import CHECKPOINT, HEIGHT, WIDTH, WheelSearch


def outcome(motor, palette):
    data = motor.data
    held = set(motor.held.values())
    reports = []
    for (name, address), color in zip(motor.boxes.items(), palette):
        xyz = data.qpos[address : address + 3]
        delivered = (
            np.linalg.norm(xyz[:2] - DISPATCH_XY) < 0.12
            and abs(xyz[2] - OUTPUT_Z - HALF_BOX[2]) < 0.025
        )
        location = (
            "in hand" if name in held else ("at dispatch" if delivered else "unheld")
        )
        reports.append(f"{color} box {location}")
    wheel = (
        "secured"
        if data.eq_active[motor.wheel.fastener]
        else ("in hands" if motor.wheel.carried else "unsecured")
    )
    return " · ".join([*reports, f"Wheel {wheel}"])


def command_issue(task, color, payload, held_color, secured):
    if task is None:
        return HELP
    if task in ("pick", "deliver", "full") and not payload and color is None:
        return "Which box? Include its English color name in the command."
    if payload in (1, 2) and task in ("deliver", "full"):
        if (
            color is not None
            and held_color is not None
            and not np.allclose(color, held_color)
        ):
            return "Holding a different box. Deliver the held box first."
        if task == "full" and secured:
            return "The wheel is already installed. Ask me to deliver the box."
    elif payload and task != "wait" and not (payload == 3 and task == "wheel_fit"):
        return "My hands are occupied. Ask me to deliver the box or fit the held wheel."
    if secured and task in ("wheel_find", "wheel_fit", "wheel_pick", "full"):
        return "The wheel is already installed. Enter another command."
    return None


def command_completed(motor, palette, task, color):
    """Report the observed result. Diagnostics never issue motor targets."""
    d = motor.data
    if task == "bench":
        return any(np.linalg.norm(d.qpos[:2] - xy[:2]) < 0.65 for xy in d.mocap_pos)
    if task == "car":
        xy = motor.wheel.hub[:2] - [0, 0.70]
        return np.linalg.norm(d.qpos[:2] - xy) < 0.22
    if task == "wheel_pick":
        return motor.wheel.carried and motor.wheel.pose[2] > WHEEL_START[2] + 0.04
    secured = bool(d.eq_active[motor.wheel.fastener])
    if task == "wheel_fit":
        return secured
    matches = [
        name
        for name, label in zip(motor.boxes, palette)
        if color is not None and np.linalg.norm(parse_color(label) - color) < 0.19
    ]
    if task == "pick":
        return any(
            name in motor.held.values()
            and d.qpos[motor.boxes[name] + 2] > INPUT_Z + HALF_BOX[2] + 0.02
            for name in matches
        )
    delivered = any(
        name not in motor.held.values()
        and np.linalg.norm(d.qpos[q : q + 3] - [*DISPATCH_XY, OUTPUT_Z + HALF_BOX[2]])
        < 0.12
        for name, q in motor.boxes.items()
        if name in matches
    )
    return delivered and (task != "full" or secured)


def start_robot(model, data, physics, policy):
    physics.reset_episode()
    motor = MotorInterface(model, data)
    data.qpos[0] = -1.55
    data.qpos[motor.q[:12]] = STAND
    data.ctrl[motor.act[:12]] = STAND
    mj.mj_forward(model, data)
    policy.reset()
    return motor


def session(args, model, data, renderer, physics, viewer, rng):
    window = CommandWindow()
    try:
        viewer.stage = "Loading SmolVLA"
        window.status.set("Loading SmolVLA and G1 motor weights…")
        window.update(onboard_rgb(renderer, data))
        viewer.sync()
        loaded = queue.Queue()

        def load_policy():
            try:
                encoder = Encoder(
                    args.device,
                    args.base_model or BASE_ID,
                    args.processor or PROCESSOR_ID,
                )
                policy = WholeBodyPolicy(args.device, encoder, args.checkpoint)
                policy.wheel_search = WheelSearch(
                    args.device, args.wheel_checkpoint or CHECKPOINT
                )
                policy.box_search = BoxSearch(
                    args.device, args.box_checkpoint or BOX_WEIGHTS
                )
                loaded.put(
                    (
                        policy,
                        CommandPolicy(
                            encoder,
                            args.device,
                            policy.n,
                            args.command_checkpoint or WEIGHTS,
                        ),
                    )
                )
            except Exception as error:  # noqa: BLE001 - re-raised on the GUI thread.
                loaded.put(error)

        threading.Thread(
            target=load_policy, name="g1-policy-loader", daemon=True
        ).start()
        queued = args.instruction
        while viewer.is_running() and not window.closed:
            event = window.update()
            if event:
                if event[0] == "close":
                    return
                queued = event[1] if event[0] == "command" else None
            try:
                policy = loaded.get(timeout=0.08)
            except queue.Empty:
                viewer.sync()
                continue
            if isinstance(policy, Exception):
                raise policy
            policy, commands = policy
            break
        else:
            return
        if policy.color_camera is None:
            raise ValueError(
                "The color workcell needs a G1 checkpoint fitted with training.fit_box_colors."
            )
        print(
            f"SmolVLA encoders + G1 motor adapter on {args.device}; camera: g1_head_rgb",
            flush=True,
        )

        palette_rng = np.random.default_rng(
            np.random.SeedSequence(args.seed).spawn(1)[0]
        )

        wheel_rng = np.random.default_rng(np.random.SeedSequence(args.seed).spawn(2)[1])
        box_rng = np.random.default_rng(np.random.SeedSequence(args.seed).spawn(3)[2])
        camera_id = model.camera("g1_head_rgb").id
        fovy = float(model.cam_fovy[camera_id])

        def new_world(randomize=True):
            if randomize:
                reset(model, data, rng)
            data.joint("service_wheel_joint").qpos[:2] = sample_wheel_xy(wheel_rng)
            scatter_boxes(model, data, box_rng)
            palette = assign_colors(model, palette_rng, args.box_colors)
            viewer.box_labels = palette
            swatches = [
                model.geom_rgba[model.body(name).geomadr.item(), :3] for name in COLORS
            ]
            window.show_colors(palette, swatches)
            motor = start_robot(model, data, physics, policy)
            viewer.episode += 1
            viewer.instruction = ""
            return motor, palette

        motor, palette = new_world(randomize=False)
        command = None
        held_color = None
        paused = False
        ticks = 0
        frame = 0
        rgb = onboard_rgb(renderer, data)
        viewer.stage = "Ready for a command"
        window.status.set("Ready. Type an English command and press Enter.")
        if queued:
            window.prompt.set(queued)
            window.submit()
        while viewer.is_running() and not window.closed:
            start = time.monotonic()
            pixel = (
                policy.wheel_search.pixel
                if command and policy.motion_label in WHEEL_APPROACH
                else None
            )
            window.target_marker = (
                None
                if pixel is None
                else ((pixel[0] + 0.5) / WIDTH, (pixel[1] + 0.5) / HEIGHT)
            )
            if command and policy.needs_box_depth:
                window.target_marker = policy.box_search.pixel
            event = window.update(rgb)
            if event:
                action, value = event
                if action == "close":
                    return
                if action == "reset":
                    motor, palette = new_world()
                    command, held_color, paused = None, None, False
                    viewer.stage = "Ready for a command"
                    window.status.set("Scene reset. Enter your next command.")
                elif action == "pause":
                    command, paused = None, True
                    viewer.stage = "Paused"
                    window.status.set("Paused. Enter a command to resume.")
                elif action == "command":
                    task, color = commands.interpret(value)
                    payload = (
                        3
                        if motor.wheel.carried
                        else 1
                        if "left" in motor.held
                        else 2
                        if "right" in motor.held
                        else 0
                    )
                    error = command_issue(
                        task,
                        color,
                        payload,
                        held_color,
                        bool(data.eq_active[motor.wheel.fastener]),
                    )
                    if not np.isfinite(data.qpos).all() or data.qpos[2] < 0.50:
                        error = "The G1 fell. Use Reset scene to stand it back up."
                    if (
                        not error
                        and task == "car"
                        and command_completed(motor, palette, task, color)
                    ):
                        error = (
                            "Already at the requested station. Enter your next command."
                        )
                    if error:
                        command = None
                        policy.idle_pose = None
                        viewer.stage = (
                            "Waiting for a command" if not paused else "Paused"
                        )
                        window.status.set(error)
                    else:
                        paused = False
                        ticks = 0
                        viewer.instruction = value
                        command = (
                            None
                            if task == "wait"
                            else (
                                task,
                                value,
                                color if color is not None else held_color,
                            )
                        )
                        if command:
                            policy.begin_command(commands, task, payload)
                            viewer.stage = "Starting"
                            window.status.set(f"Executing: {value}")
                        else:
                            policy.idle_pose = None
                            viewer.stage = "Waiting for a command"
                            window.status.set(
                                "Holding position. Enter your next command."
                            )
            if not paused:
                depth = None
                if command and policy.needs_image and policy.needs_box_depth:
                    rgb, depth = onboard_rgbd(renderer, data)
                elif (command and policy.needs_image) or (
                    not command and frame % 5 == 0
                ):
                    rgb = onboard_rgb(renderer, data)
                state, last = proprio(motor), motor.targets()
                if command:
                    task, text, color = command
                    camera = (
                        data.cam_xpos[camera_id],
                        data.cam_xmat[camera_id].reshape(3, 3),
                        fovy,
                    )
                    inference_start = time.monotonic()
                    targets = policy.action(
                        rgb[2::5, 2::5],
                        state,
                        last,
                        text,
                        wheel_rgb=rgb,
                        camera=camera,
                        depth=depth,
                    )
                    viewer.policy_ms = (time.monotonic() - inference_start) * 1000
                    if viewer.stage != policy.stage_name:
                        viewer.stage = policy.stage_name
                        window.status.set(f"{policy.stage_name} · {text}")
                    if targets is not None:
                        motor.apply(targets, physics)
                        if motor.held and held_color is None:
                            held_color = color
                        elif not motor.held:
                            held_color = None
                        ticks += 1
                    if targets is None or ticks >= args.steps:
                        completed = (
                            policy.wheel_search.xy is not None
                            if task == "wheel_find"
                            else command_completed(motor, palette, task, color)
                        )
                        result = policy.stop_reason or (
                            "Control step limit reached"
                            if targets is not None
                            else "Task complete"
                            if completed
                            else "Goal not reached"
                        )
                        if (
                            completed
                            and task == "wheel_find"
                            and policy.stop_reason is None
                        ):
                            result = "Loose wheel located in the head camera"
                        viewer.stage = "Waiting for a command"
                        window.status.set(
                            f"{result}. {outcome(motor, palette)}. Enter your next command."
                        )
                        print(window.status.get(), flush=True)
                        command = None
                        policy.idle_pose = None
                        window.ready()
                else:
                    inference_start = time.monotonic()
                    targets = policy.idle(state, last)
                    viewer.policy_ms = (time.monotonic() - inference_start) * 1000
                    motor.apply(targets, physics)
                frame += 1
                if not np.isfinite(data.qpos).all() or data.qpos[2] < 0.50:
                    paused, command = True, None
                    viewer.stage = "G1 fell"
                    window.status.set(
                        "The G1 fell. Use Reset scene to stand it back up."
                    )
            viewer.sync()
            time.sleep(max(0, 0.02 - (time.monotonic() - start)))
    finally:
        window.close()
