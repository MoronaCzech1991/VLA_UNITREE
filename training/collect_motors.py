"""Generate simulated expert motor labels for offline imitation learning."""

import argparse
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from g1_motor import MotorInterface
from g1_vla import proprio
from head_camera import onboard_rgb
from teacher import Physics, build, reset
from training.viewer import training_view
from walking_delivery import Delivery, Walker


def collect(args):
    model = build(args.assets, "assembly-line", walking=True)
    data = mj.MjData(model)
    dynamics = (
        build(args.assets, physics_only=True, walking=True) if args.device == "cuda:0" else None
    )
    physics = Physics(model, data, args.device, dynamics_model=dynamics, walking=True)
    walker = Walker(model, data, args.device)
    args.output.mkdir(exist_ok=True, parents=True)
    with (
        training_view(model, data, args.show) as viewer,
        mj.Renderer(model, height=48, width=64) as head,
        mj.Renderer(model, height=240, width=320) as teacher_cam,
    ):
        for seed in range(args.seed, args.seed + args.episodes):
            for task_name in ("full", "car"):
                path = args.output / f"{seed}-{task_name}.npz"
                if path.exists():
                    continue
                collect_episode(
                    model, data, physics, walker, head, teacher_cam, seed, task_name, path, viewer
                )


def collect_episode(model, data, physics, walker, head, teacher_cam, seed, task_name, path, viewer):
    reset(model, data, np.random.default_rng(seed))
    physics.reset_episode()
    data.qpos[0] = -1.55
    walker.reset()
    mj.mj_forward(model, data)
    task = Delivery(model, data, walker, physics, viewer)
    task.realtime = False
    motor = MotorInterface(model, data)
    frames, observations, actions, stages, goals = [], [], [], [], []

    def record():
        if len(actions) % 10 == 0:
            frames.append(onboard_rgb(head, data))
        observations.append(proprio(motor))
        actions.append(motor.targets())
        stages.append(task.viewer.stage)
        goals.append([*task.goal, math.cos(task.heading), math.sin(task.heading)])

    task.motor_observer = record
    if task_name == "full":
        ok = task.execute(teacher_cam) and task.wheel.install(task)
    else:
        route = [
            ((-1.55, -2.32), 0),
            ((3.67, -2.32), 0),
            ((3.67, -2.32), math.pi / 2),
            ((3.67, 1.686), math.pi / 2),
            ((4.36, 1.686), math.pi / 2),
        ]
        ok = all(task.navigate(f"car {i}", xy, yaw) for i, (xy, yaw) in enumerate(route))
    if not ok:
        raise RuntimeError(f"Incomplete demonstration for {seed} {task_name}")
    end = len(actions)
    for _ in range(60):
        task.tick()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        rgb=frames,
        state=observations,
        action=actions,
        stage=stages,
        goal=np.asarray(goals, np.float32),
        end=end,
    )
    tmp.replace(path)
    print(f"Recorded {path}: {end} motor targets.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--show", action="store_true", help="Display the simulated demonstrations")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=120)
    collect(parser.parse_args())
