"""Render labeled onboard images of the loose wheel for offline training."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from scenes.assembly_line import sample_wheel_xy
from teacher import build, reset
from training.viewer import training_view
from walking_delivery import LEGS, STAND
from wheel_vision import HEIGHT as H
from wheel_vision import WIDTH as W


def collect(args):
    rng = np.random.default_rng(args.seed)
    model = build(args.assets, "assembly-line", walking=True)
    data = mj.MjData(model)
    camera = model.camera("g1_head_rgb")
    f = H / (2 * np.tan(np.deg2rad(camera.fovy.item() / 2)))
    wheel = model.body("service_wheel").id
    wheel_geoms = np.flatnonzero(model.geom_bodyid == wheel)
    legs = [model.joint(name).qposadr.item() for name in LEGS]
    frames, labels, poses, wheels = [], [], [], []
    with (
        training_view(model, data, True) as viewer,
        mj.Renderer(model, height=H, width=W) as render,
    ):
        for i in range(args.count):
            if not viewer.is_running():
                raise SystemExit("Training viewer closed.")
            reset(model, data, rng)
            wheel_xy = sample_wheel_xy(rng)
            q = data.joint("service_wheel_joint").qpos
            q[:2] = wheel_xy
            radius = rng.uniform(0.72, 2.4) if i % 3 == 0 else rng.uniform(1, 5.2)
            angle = rng.uniform(-np.pi, np.pi)
            if i % 5 == 0:
                angle = rng.normal(np.pi / 2, 0.14)
            xy = wheel_xy - radius * np.array([np.cos(angle), np.sin(angle)])
            yaw = angle + (
                rng.uniform(-np.pi, np.pi) if i % 4 == 0 else rng.uniform(-0.88, 0.88)
            )
            if i % 8 == 3:
                xy = np.array([4.3, 1.5]) + rng.uniform(-0.5, 0.5, 2)
                yaw = rng.uniform(-np.pi, np.pi)
            data.qpos[:2] = xy
            data.qpos[2] += rng.uniform(-0.06, 0.04)
            qyaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            tilt = np.zeros(4)
            mj.mju_euler2Quat(tilt, rng.uniform(-0.065, 0.065, 3), "xyz")
            mj.mju_mulQuat(data.qpos[3:7], qyaw, tilt)
            data.qpos[legs] = STAND
            mj.mj_forward(model, data)
            render.update_scene(data, camera=camera.id)
            frames.append(render.render().copy())
            render.enable_segmentation_rendering()
            seg = render.render()
            render.disable_segmentation_rendering()
            mask = (seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)) & np.isin(
                seg[:, :, 0], wheel_geoms
            )
            pos, rot = data.cam_xpos[camera.id], data.cam_xmat[camera.id].reshape(3, 3)
            v = (q[:3] - pos) @ rot
            uv = np.array([(W - 1) / 2, (H - 1) / 2]) + f * v[:2] * [1, -1] / max(
                0.001, -v[2]
            )
            visible = (
                v[2] < 0
                and mask.sum() >= 18
                and np.all(uv >= 2)
                and np.all(uv < [W - 2, H - 2])
            )
            labels.append(uv if visible else [-1, -1])
            poses.append(np.r_[pos, rot.ravel()])
            wheels.append(q[:3].copy())
            if i % 8 == 0:
                viewer.sync()
            if (i + 1) % 100 == 0:
                print(f"Rendered {i + 1}/{args.count} head-camera views.", flush=True)
    np.savez_compressed(
        args.output,
        frames=frames,
        centers=np.float32(labels),
        poses=poses,
        wheels=wheels,
        focal=f,
    )
    print(f"Saved {len(frames)} images to {args.output}.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", default=711, type=int)
    p.add_argument("--count", default=1200, type=int)
    collect(p.parse_args())
