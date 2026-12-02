"""Train a box reader from RGB-D observations and offline simulator labels."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch.nn import functional as F

from box_colors import assign_colors, paint_boxes
from box_layout import scatter_boxes
from box_vision import BoxReader, candidates
from head_camera import onboard_rgbd
from teacher import COLORS, boxes, build, reset
from training.viewer import training_view
from walking_delivery import LEGS, STAND


def collect(args):
    m = build(args.assets, "assembly-line", walking=True, mobile_boxes=True)
    d = mj.MjData(m)
    rng = np.random.default_rng(args.seed)
    cam = m.camera("g1_head_rgb").id
    q = np.array(list(boxes(m).values()))
    geoms = [m.body(name).geomadr.item() for name in COLORS]
    legs = [m.joint(name).qposadr.item() for name in LEGS]
    features, targets = [], []
    with (
        training_view(m, d, True) as view,
        mj.Renderer(m, height=240, width=320) as render,
    ):
        for i in range(args.count):
            if not view.is_running():
                raise SystemExit("Training viewer closed.")
            reset(m, d, rng)
            scatter_boxes(m, d, rng)
            assign_colors(m, rng)
            if i % 3:
                paint_boxes(m, rng.uniform(0, 1, (2, 3)))
            centers = d.qpos[q[:, None] + np.arange(2)].copy()
            delta = rng.uniform(0.35, 3.8) * np.array(
                [np.cos(a := rng.uniform(-np.pi, np.pi)), np.sin(a)]
            )
            d.qpos[:2] = centers[i % 2] - delta
            yaw = np.arctan2(*delta[::-1]) + rng.uniform(-0.74, 0.74)
            d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            d.qpos[legs] = STAND
            d.qpos[2] += rng.uniform(-0.07, 0.07)
            mj.mj_forward(m, d)
            rgb, depth = onboard_rgbd(render, d)
            pose = (
                d.cam_xpos[cam],
                d.cam_xmat[cam].reshape(3, 3),
                float(m.cam_fovy[cam]),
            )
            for xy, _, values in candidates(rgb, depth, pose):
                dist = np.linalg.norm(centers - xy, axis=1)
                k = dist.argmin()
                known = dist[k] < 0.07
                features.append(values)
                targets.append([*m.geom_rgba[geoms[k], :3], float(known)])
            if i % 12 == 0:
                view.sync()
    return np.asarray(features), np.float32(targets)


def main(args):
    x, y = collect(args)
    rng = np.random.default_rng(args.seed)
    split = rng.permutation(len(x))
    train, val = np.split(split, [int(0.85 * len(x))])
    torch.manual_seed(args.seed)
    net = BoxReader().to(args.device)
    x, y = [torch.as_tensor(a, device=args.device) for a in (x, y)]
    if not len(train) or y[train, 3].sum() < 50:
        raise ValueError("Too few labeled box views.")
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(1250):
        ids = rng.choice(train, min(200, len(train)))
        color, logits = net(x[ids])
        truth = y[ids]
        pos = truth[:, 3].bool()
        weight = (1 - truth[:, 3].mean()).clamp(0.15, 0.85)
        loss = F.smooth_l1_loss(
            color[pos], truth[pos, :3], beta=0.03
        ) + 0.25 * F.binary_cross_entropy_with_logits(
            logits, truth[:, 3], weight=torch.where(pos, weight, 1 - weight)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.inference_mode():
        color, logits = net(x[val])
        pos = y[val, 3].bool()
        print(
            "Validation patches:",
            len(val),
            "positive:",
            int(pos.sum()),
            "median RGB error:",
            (color[pos] - y[val][pos, :3]).norm(dim=1).median().item(),
            "shape confidence:",
            logits[pos].sigmoid().median().item(),
            flush=True,
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.output, **{k: v.cpu().numpy() for k, v in net.state_dict().items()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--count", type=int, default=950)
    p.add_argument("--seed", type=int, default=2174)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", required=True, type=Path)
    main(p.parse_args())
