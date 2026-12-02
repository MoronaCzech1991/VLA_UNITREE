"""Measure language-conditioned pickup on held-out placements using the live head camera."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from box_colors import assign_colors
from command_policy import WEIGHTS, CommandPolicy
from g1_console import start_robot
from g1_vla import BASE_ID, PROCESSOR_ID, Encoder, WholeBodyPolicy, proprio
from head_camera import onboard_rgb
from teacher import Physics, build, reset
from training.viewer import training_view


def evaluate(args):
    model = build(args.assets, "assembly-line", walking=True)
    data = mj.MjData(model)
    dynamics = build(args.assets, physics_only=True, walking=True) if args.device == "cuda:0" else None
    physics = Physics(model, data, args.device, dynamics_model=dynamics, walking=True)
    encoder = Encoder(args.device, args.base_model, args.processor)
    policy = WholeBodyPolicy(args.device, encoder, args.checkpoint)
    commands = CommandPolicy(encoder, args.device, policy.n, args.command_checkpoint)
    tests = [
        (42, ("blue", "red"), 0), (42, ("blue", "red"), 1),
        (73, ("blue", "red"), 0), (73, ("blue", "red"), 1),
        (18, ("black", "white"), 0), (18, ("black", "white"), 1),
        (66, ("sky blue", "mint green"), 0), (66, ("sky blue", "mint green"), 1),
        (98, None, 0), (99, None, 1),
        (23, ("blue", "red"), "yellow"), (98, ("red", "charcoal"), "brown"),
    ]
    passed = 0
    with (training_view(model, data, not args.headless) as view,
          mj.Renderer(model, height=240, width=320) as renderer):
        for seed, names, expected in tests:
            rng = np.random.default_rng(seed)
            reset(model, data, rng)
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
            for step in range(600):
                if not view.is_running():
                    raise SystemExit("Evaluation stopped by the user.")
                if policy.needs_image:
                    rgb = onboard_rgb(renderer, data)[2::5, 2::5]
                action = policy.action(rgb, proprio(motor), motor.targets(), command)
                if action is None or data.qpos[2] < 0.5:
                    break
                motor.apply(action, physics)
                if step % 5 == 0:
                    view.sync()
            delta = data.qpos[addresses] - initial
            moved = np.linalg.norm(delta, axis=1)
            if absent:
                ok = bool(policy.stop_reason) and not motor.held and max(moved) < 0.01
            else:
                target = list(motor.boxes)[expected]
                ok = (set(motor.held.values()) == {target} and delta[expected, 2] > 0.02
                      and moved[1 - expected] < 0.01 and policy.stop_reason is None)
            ok = ok and data.qpos[2] > 0.5 and step < 599
            print(f"{'PASS' if ok else 'FAIL'} seed={seed} {command} "
                  f"lift_cm={np.round(delta[:, 2] * 100, 1)}"
                  + (f" ({policy.stop_reason or 'incomplete pickup'})" if not ok else ""), flush=True)
            passed += int(ok)
    print(f"{passed}/{len(tests)} trials passed.", flush=True)
    return passed == len(tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--command-checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--base-model", default=BASE_ID)
    parser.add_argument("--processor", default=PROCESSOR_ID)
    parser.add_argument("--headless", action="store_true", help="Run without the native viewer for CI")
    raise SystemExit(0 if evaluate(parser.parse_args()) else 1)
