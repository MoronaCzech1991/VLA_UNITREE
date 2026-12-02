"""Interactive, simulation-only whole-body VLA loop."""

import queue
import threading
import time

import mujoco as mj
import numpy as np

from box_colors import assign_colors
from command_window import CommandWindow
from g1_motor import MotorInterface
from g1_vla import BASE_ID, PROCESSOR_ID, Encoder, WholeBodyPolicy, proprio
from head_camera import onboard_rgb
from teacher import COLORS, DISPATCH_XY, HALF_BOX, OUTPUT_Z, reset
from walking_delivery import STAND


def outcome(motor, palette):
    data = motor.data
    held = set(motor.held.values())
    reports = []
    for (name, address), color in zip(motor.boxes.items(), palette):
        xyz = data.qpos[address : address + 3]
        delivered = (np.linalg.norm(xyz[:2] - DISPATCH_XY) < 0.12
                     and abs(xyz[2] - OUTPUT_Z - HALF_BOX[2]) < 0.025)
        location = "in hand" if name in held else ("at dispatch" if delivered else "unheld")
        reports.append(f"{color} box {location}")
    wheel = "secured" if data.eq_active[motor.wheel.fastener] else (
        "in hands" if motor.wheel.carried else "unsecured")
    return " · ".join([*reports, f"Wheel {wheel}"])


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
                    args.device, args.base_model or BASE_ID, args.processor or PROCESSOR_ID
                )
                loaded.put(WholeBodyPolicy(args.device, encoder, args.checkpoint))
            except Exception as error:  # noqa: BLE001 - re-raised on the GUI thread.
                loaded.put(error)

        threading.Thread(target=load_policy, name="g1-policy-loader", daemon=True).start()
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
            break
        else:
            return
        if policy.color_camera is None:
            raise ValueError("The color workcell needs a G1 checkpoint fitted with training.fit_box_colors.")
        print(
            f"SmolVLA encoders + G1 motor adapter on {args.device}; camera: g1_head_rgb", flush=True
        )

        palette_rng = np.random.default_rng(np.random.SeedSequence(args.seed).spawn(1)[0])

        def new_world(randomize=True):
            if randomize:
                reset(model, data, rng)
            palette = assign_colors(model, palette_rng, args.box_colors)
            viewer.box_labels = palette
            swatches = [model.geom_rgba[model.body(name).geomadr.item(), :3] for name in COLORS]
            window.show_colors(palette, swatches)
            motor = start_robot(model, data, physics, policy)
            viewer.episode += 1
            viewer.instruction = ""
            return motor, palette

        motor, palette = new_world(randomize=False)
        prompt = None
        viewer.stage = "Ready"
        window.status.set("Ready. Type an English command and click Execute.")
        if queued:
            window.prompt.set(queued)
            window.submit()
        rgb = onboard_rgb(renderer, data)
        ticks = 0
        while viewer.is_running() and not window.closed:
            start = time.monotonic()
            event = window.update(rgb)
            if event:
                action, value = event
                if action == "close":
                    return
                if action == "reset":
                    motor, palette = new_world()
                    rgb = onboard_rgb(renderer, data)
                    prompt = None
                    viewer.stage = "Ready"
                elif action == "pause":
                    prompt = None
                    viewer.stage = "Paused"
                elif action == "command":
                    if data.qpos[2] < 0.50:
                        window.status.set("The G1 fell. Use Reset scene before another command.")
                        continue
                    prompt = value
                    viewer.instruction = prompt
                    viewer.stage = "VLA joint control"
                    policy.new_instruction()
                    ticks = 0
                window.status.set(viewer.stage if not prompt else f"Executing: {prompt}")
            if prompt:
                if policy.needs_image:
                    rgb = onboard_rgb(renderer, data)
                # The displayed frame is the source of the policy's downsampled RGB input.
                small = rgb[2::5, 2::5]
                targets = policy.action(small, proprio(motor), motor.targets(), prompt)
                if targets is None:
                    viewer.stage = policy.stop_reason or "Policy stopped"
                    prompt = None
                else:
                    motor.apply(targets, physics)
                    ticks += 1
                    if not np.isfinite(data.qpos).all() or data.qpos[2] < 0.50:
                        viewer.stage = "Trial ended: G1 fell"
                        prompt = None
                    elif ticks >= args.steps:
                        viewer.stage = "Trial ended: control step limit"
                        prompt = None
                if not prompt:
                    report = f"{viewer.stage}. {outcome(motor, palette)}"
                    window.status.set(report)
                    print(report, flush=True)
                    rgb = onboard_rgb(renderer, data)
            viewer.sync()
            time.sleep(max(0, (0.02 if prompt else 0.06) - (time.monotonic() - start)))
    finally:
        window.close()
