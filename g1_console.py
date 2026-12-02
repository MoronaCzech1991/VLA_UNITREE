"""Interactive, simulation-only whole-body VLA loop."""

import queue
import threading
import time

import mujoco as mj
import numpy as np

from command_window import CommandWindow
from g1_motor import MotorInterface
from g1_vla import BASE_ID, PROCESSOR_ID, VLM_PERIOD, Encoder, WholeBodyPolicy, proprio
from head_camera import onboard_rgb
from teacher import DISPATCH_XY, HALF_BOX, OUTPUT_Z, reset
from walking_delivery import STAND


def outcome(motor):
    data = motor.data
    blue = data.qpos[motor.boxes["azul"] : motor.boxes["azul"] + 3]
    held = any(color == "azul" for color, _ in motor.held.values())
    delivered = (
        np.linalg.norm(blue[:2] - DISPATCH_XY) < 0.12
        and abs(blue[2] - OUTPUT_Z - HALF_BOX[2]) < 0.025
    )
    box = "in hand" if held else ("at dispatch" if delivered else "unheld")
    wheel = (
        "secured"
        if data.eq_active[motor.wheel.fastener]
        else ("in hands" if motor.wheel.carried else "unsecured")
    )
    address = motor.boxes["marrom"]
    orange_moved = np.linalg.norm(data.qpos[address : address + 3] - motor.orange_start) > 0.04
    orange = "moved" if orange_moved else "at pickup"
    return f"Blue box {box} · Wheel {wheel} · Orange box {orange}"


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
        print(
            f"SmolVLA encoders + G1 motor adapter on {args.device}; camera: g1_head_rgb", flush=True
        )

        def new_world(randomize=True):
            if randomize:
                reset(model, data, rng)
            physics.reset_episode()
            motor = MotorInterface(model, data)
            data.qpos[0] = -1.55
            data.qpos[motor.q[:12]] = STAND
            data.ctrl[motor.act[:12]] = STAND
            mj.mj_forward(model, data)
            policy.reset()
            viewer.episode += 1
            viewer.instruction = ""
            return motor

        motor = new_world(randomize=False)
        prompt = None
        viewer.stage = "Ready"
        window.status.set("Ready. Type a command and click Execute.")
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
                    motor = new_world()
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
                if policy.count % VLM_PERIOD == 0 or policy.remaining <= 0:
                    rgb = onboard_rgb(renderer, data)
                # The displayed frame is the source of the policy's downsampled RGB input.
                small = rgb[2::5, 2::5]
                targets = policy.action(small, proprio(motor), motor.targets(), prompt)
                if targets is None:
                    viewer.stage = "Policy stopped"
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
                    report = f"{viewer.stage}. {outcome(motor)}"
                    window.status.set(report)
                    print(report, flush=True)
                    rgb = onboard_rgb(renderer, data)
            viewer.sync()
            time.sleep(max(0, (0.02 if prompt else 0.06) - (time.monotonic() - start)))
    finally:
        window.close()
