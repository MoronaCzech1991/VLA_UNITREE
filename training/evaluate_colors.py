"""Measure language-conditioned pickup on held-out placements using the live head camera."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from box_colors import assign_colors
from box_layout import scatter_boxes
from box_vision import WEIGHTS as BOX_WEIGHTS
from box_vision import BoxSearch
from command_policy import WEIGHTS, CommandPolicy
from g1_console import start_robot
from g1_vla import BASE_ID, PROCESSOR_ID, Encoder, WholeBodyPolicy, proprio
from head_camera import onboard_rgb, onboard_rgbd
from scenes.assembly_line import sample_wheel_xy
from teacher import Physics, build, reset
from training.viewer import training_view
from wheel_vision import WheelSearch


def evaluate(args):
    model = build(args.assets, "assembly-line", walking=True, mobile_boxes=True)
    data = mj.MjData(model)
    dynamics = (
        build(args.assets, physics_only=True, walking=True, mobile_boxes=True)
        if args.device == "cuda:0"
        else None
    )
    physics = Physics(model, data, args.device, dynamics_model=dynamics, walking=True)
    encoder = Encoder(args.device, args.base_model, args.processor)
    policy = WholeBodyPolicy(args.device, encoder, args.checkpoint)
    policy.box_search = BoxSearch(args.device, args.box_checkpoint)
    policy.wheel_search = WheelSearch(args.device)
    cid = model.camera("g1_head_rgb").id
    commands = CommandPolicy(encoder, args.device, policy.n, args.command_checkpoint)
    tests = [
        (42, ("blue", "red"), 0),
        (42, ("blue", "red"), 1),
        (73, ("blue", "red"), 0),
        (73, ("blue", "red"), 1),
        (18, ("black", "white"), 0),
        (18, ("black", "white"), 1),
        (66, ("sky blue", "mint green"), 0),
        (66, ("sky blue", "mint green"), 1),
        (98, None, 0),
        (99, None, 1),
        (23, ("blue", "red"), "yellow"),
        (98, ("red", "charcoal"), "brown"),
    ]
    if args.seeds:
        tests = [trial for trial in tests if trial[0] in args.seeds]
    if not tests:
        raise ValueError("No matching evaluation seeds.")
    passed = 0
    with (
        training_view(model, data, not args.headless) as view,
        mj.Renderer(model, height=240, width=320) as renderer,
    ):
        for seed, names, expected in tests:
            rng = np.random.default_rng(seed)
            reset(model, data, rng)
            wheel_seed = np.random.SeedSequence(seed).spawn(2)[1]
            data.joint("service_wheel_joint").qpos[:2] = sample_wheel_xy(
                np.random.default_rng(wheel_seed)
            )
            scatter_boxes(
                model,
                data,
                np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2]),
            )
            colors = assign_colors(model, rng, names)
            motor = start_robot(model, data, physics, policy)
            addresses = np.array(list(motor.boxes.values()))[:, None] + np.arange(3)
            initial = data.qpos[addresses].copy()
            absent = isinstance(expected, str)
            query = expected if absent else colors[expected]
            command = f"Pick up the {query} box."
            task, _ = commands.interpret(command)
            if task != "pick":
                print(f"FAIL seed={seed} {command} classified as {task}", flush=True)
                continue
            policy.begin_command(commands, task, 0)
            print(
                f"Testing {command} at {initial[:, :2].round(2).tolist()}", flush=True
            )
            visible = None
            if not absent:
                renderer.update_scene(data, camera=cid)
                renderer.enable_segmentation_rendering()
                try:
                    seg = renderer.render()
                    body = model.body(list(motor.boxes)[expected]).id
                    visible = (
                        np.count_nonzero(
                            (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
                            & np.isin(
                                seg[:, :, 0], np.flatnonzero(model.geom_bodyid == body)
                            )
                        )
                        >= 3
                    )
                finally:
                    renderer.disable_segmentation_rendering()
            stage = None
            for step in range(3500):
                if not view.is_running():
                    raise SystemExit("Evaluation stopped by the user.")
                depth = None
                if policy.needs_image:
                    if policy.needs_box_depth:
                        rgb, depth = onboard_rgbd(renderer, data)
                    else:
                        rgb = onboard_rgb(renderer, data)
                camera = (
                    data.cam_xpos[cid],
                    data.cam_xmat[cid].reshape(3, 3),
                    model.cam_fovy[cid],
                )
                action = policy.action(
                    rgb[2::5, 2::5],
                    proprio(motor),
                    motor.targets(),
                    command,
                    wheel_rgb=rgb,
                    depth=depth,
                    camera=camera,
                )
                if stage != policy.stage_name or step % 500 == 0:
                    stage = policy.stage_name
                    print(
                        f"{step:4} {stage} robot={data.qpos[:2].round(2)} observed={policy.box_search.xy}",
                        flush=True,
                    )
                if action is None or data.qpos[2] < 0.5:
                    break
                motor.apply(action, physics)
                if step % 12 == 0:
                    view.sync()
            if policy.stop_reason:
                print(
                    f"Last visual range {policy.box_search.best_range:.2f} m, "
                    f"missed frames {policy.box_search.missing}, final pose {data.qpos[:7].round(2)}",
                    flush=True,
                )
            delta = data.qpos[addresses] - initial
            moved = np.linalg.norm(delta, axis=1)
            search = policy.box_search
            if absent:
                ok = (
                    search.rotation is None
                    and policy.wheel_search.turn >= 8 * np.pi
                    and bool(policy.stop_reason)
                    and not motor.held
                    and max(moved) < 0.01
                )
            else:
                target = list(motor.boxes)[expected]
                ok = (
                    set(motor.held.values()) == {target}
                    and delta[expected, 2] > 0.02
                    and moved[1 - expected] < 0.01
                    and policy.stop_reason is None
                    and search.frames >= 3
                    and search.xy is not None
                    and np.linalg.norm(search.xy - initial[expected, :2]) < 0.075
                )
            ok = ok and data.qpos[2] > 0.5 and step < 3499
            print(
                f"{'PASS' if ok else 'FAIL'} seed={seed} {command} "
                f"initially_visible={visible} lift_cm={np.round(delta[:, 2] * 100, 1)}"
                + (f" ({policy.stop_reason or 'incomplete pickup'})" if not ok else ""),
                flush=True,
            )
            passed += int(ok)
    print(f"{passed}/{len(tests)} trials passed.", flush=True)
    return passed == len(tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--command-checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--box-checkpoint", type=Path, default=BOX_WEIGHTS)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--base-model", default=BASE_ID)
    parser.add_argument("--processor", default=PROCESSOR_ID)
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="Run the trials with these seed numbers"
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run without the native viewer for CI"
    )
    raise SystemExit(0 if evaluate(parser.parse_args()) else 1)
