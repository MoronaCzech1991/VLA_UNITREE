"""Measure search, camera localization and wheel pickup in the live assembly simulation."""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from command_policy import WEIGHTS, CommandPolicy
from g1_console import start_robot
from g1_vla import BASE_ID, PROCESSOR_ID, Encoder, WholeBodyPolicy, proprio
from head_camera import onboard_rgb
from scenes.assembly_line import sample_wheel_xy
from teacher import Physics, build, reset
from training.viewer import training_view
from wheel_vision import CHECKPOINT, WheelSearch


def benchmark_scan(encoder, detector, rgb, camera):
    """Time one second of blind-search vision work on a fixed onboard frame."""
    small = rgb[2::5, 2::5][None]
    device = encoder.device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def sample(use_encoder):
        detector.begin()
        sync()
        start = time.perf_counter()
        for i in range(10):
            detector.observe(rgb, camera)
            if use_encoder and i % 2 == 0:
                encoder.vision(small)
        sync()
        return (time.perf_counter() - start) * 1000

    sample(True)
    timings = {False: [], True: []}
    for repeat in range(4):
        for use_encoder in (True, False) if repeat % 2 else (False, True):
            timings[use_encoder].append(sample(use_encoder))
    detector.reset()
    full, compact = (np.median(timings[mode]) for mode in (True, False))
    print(
        f"Scan vision on {device} (fixed frame, per simulated second): "
        f"{full:.1f} ms with 5 extra SmolVLA passes, {compact:.1f} ms with the detector alone.",
        flush=True,
    )


def evaluate(args):
    m = build(args.assets, "assembly-line", walking=True)
    d = mj.MjData(m)
    dyn = (
        build(args.assets, physics_only=True, walking=True)
        if args.device == "cuda:0"
        else None
    )
    phys = Physics(m, d, args.device, dynamics_model=dyn, walking=True)
    enc = Encoder(args.device, args.base_model, args.processor)
    policy = WholeBodyPolicy(args.device, enc)
    policy.wheel_search = WheelSearch(args.device, args.wheel_checkpoint)
    commands = CommandPolicy(enc, args.device, policy.n, WEIGHTS)
    cid = m.camera("g1_head_rgb").id
    passed = 0
    with (
        training_view(m, d, True) as view,
        mj.Renderer(m, height=240, width=320) as render,
    ):
        for index, seed in enumerate(args.seeds):
            rng = np.random.default_rng(seed)
            reset(m, d, rng)
            xy = sample_wheel_xy(
                np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
            )
            d.joint("service_wheel_joint").qpos[:2] = xy
            motor = start_robot(m, d, phys, policy)
            # Ground truth is restricted to labeling and scoring this evaluation.
            render.update_scene(d, camera=cid)
            render.enable_segmentation_rendering()
            seg = render.render()
            render.disable_segmentation_rendering()
            ids = np.flatnonzero(m.geom_bodyid == m.body("service_wheel").id)
            visible = (
                np.count_nonzero(
                    (seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM))
                    & np.isin(seg[:, :, 0], ids)
                )
                >= 16
            )
            if args.benchmark_scan and index == 0:
                benchmark_scan(
                    enc,
                    policy.wheel_search,
                    onboard_rgb(render, d),
                    (
                        d.cam_xpos[cid],
                        d.cam_xmat[cid].reshape(3, 3),
                        float(m.cam_fovy[cid]),
                    ),
                )
            msg = "Pick up the wheel."
            task, _ = commands.interpret(msg)
            policy.begin_command(commands, task, 0)
            moved = False
            acquired_tick = None
            searches = 0
            last_stage = None
            scan = 0.0
            tick_ms = []
            for tick in range(3800):
                if not view.is_running():
                    raise SystemExit("Viewer closed.")
                if (
                    args.move_after_detection
                    and not moved
                    and acquired_tick is not None
                    and tick - acquired_tick > 32
                ):
                    # Evaluation intervention only. The policy has no access to the new pose.
                    xy = np.array([1.13 if xy[0] < 0 else -2.35, -1.31])
                    motor.wheel.pose[:2] = xy
                    motor.wheel.velocity[:] = 0
                    mj.mj_forward(m, d)
                    moved = True
                if policy.needs_image:
                    rgb = onboard_rgb(render, d)
                camera = (
                    d.cam_xpos[cid],
                    d.cam_xmat[cid].reshape(3, 3),
                    float(m.cam_fovy[cid]),
                )
                inference_start = time.perf_counter()
                u = policy.action(
                    rgb[2::5, 2::5],
                    proprio(motor),
                    motor.targets(),
                    msg,
                    wheel_rgb=rgb,
                    camera=camera,
                )
                tick_ms.append(1000 * (time.perf_counter() - inference_start))
                stage = policy.stage_name
                if stage != last_stage:
                    entered = tick
                    if stage == "Searching for the loose wheel":
                        searches += 1
                    elif acquired_tick is None and policy.wheel_search.xy is not None:
                        acquired_tick = tick
                if tick - entered > 1500:
                    break
                if stage != last_stage or tick % 400 == 0:
                    print(
                        f"{seed} {tick:4} {stage}  xy={d.qpos[:2].round(2)} tire={motor.wheel.pose[:3].round(2)} est={None if policy.wheel_search.xy is None else policy.wheel_search.xy.round(3)}",
                        flush=True,
                    )
                    last_stage = stage
                if stage == "Searching for the loose wheel":
                    scan = policy.wheel_search.turn
                if u is None or d.qpos[2] < 0.5:
                    break
                motor.apply(u, phys)
                if tick % 12 == 0:
                    view.sync()
            hit = policy.wheel_search.xy
            err = np.inf if hit is None else np.linalg.norm(hit - xy)
            lifted = motor.wheel.carried and motor.wheel.pose[2] > 0.42
            ok = lifted and err < 0.1 and d.qpos[2] > 0.5 and (visible or scan > 0.1)
            ok = ok and (not args.move_after_detection or (moved and searches >= 2))
            print(
                f"{'PASS' if ok else 'FAIL'} seed={seed} initial_visible={visible} wheel={xy.round(2)} scan_deg={np.degrees(scan):.0f} center_error_cm={err * 100:.1f} wheel_z={motor.wheel.pose[2]:.3f} held={motor.wheel.carried}",
                flush=True,
            )
            median, p95 = np.percentile(tick_ms, [50, 95])
            print(
                f"Policy tick on {args.device}: median {median:.2f} ms, p95 {p95:.2f} ms."
            )
            passed += int(ok)
    print(f"{passed}/{len(args.seeds)} randomized wheel pickups passed.", flush=True)
    return passed == len(args.seeds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--base-model", default=BASE_ID)
    p.add_argument("--processor", default=PROCESSOR_ID)
    p.add_argument("--wheel-checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument(
        "--move-after-detection",
        action="store_true",
        help="Move the wheel once after acquisition to test visual reacquisition.",
    )
    p.add_argument(
        "--benchmark-scan",
        action="store_true",
        help="Compare active-search vision cost with and without refreshing the large encoder.",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 4, 2, 45, 157])
    raise SystemExit(0 if evaluate(p.parse_args()) else 1)
