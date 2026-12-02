"""Fit the wheel heatmap and blind exploration heads from simulated observations."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from wheel_vision import CHECKPOINT, WheelNet


def tensor_data(path, device):
    with np.load(path) as d:
        return (
            torch.from_numpy(d["frames"]).to(device).permute(0, 3, 1, 2),
            torch.from_numpy(d["centers"]).to(device),
        )


def evaluate(net, data):
    net.eval()
    preds, scores = [], []
    with torch.inference_mode():
        for rgb in data[0].split(32):
            conf, xy = net.decode(net(rgb.float() / 255))
            preds.append(xy)
            scores.append(conf)
    xy = torch.cat(preds)
    score = torch.cat(scores)
    valid = data[1][:, 0] >= 0
    dist = (xy - data[1]).norm(dim=1)
    report = (
        int(((score > 0.7) & valid & (dist < 4)).sum()),
        int(valid.sum()),
        int(((score > 0.7) & ~valid).sum()),
        int((~valid).sum()),
    )
    return report


def train_approach(net, dev):
    """Distill collision-clearing wheel approaches from randomized robot-to-rim offsets."""
    opt = torch.optim.Adam(net.approach.parameters(), lr=0.004)
    for it in range(1600):
        rel = (torch.rand(512, 2, device=dev) * 2 - 1) * (2.0 if it % 2 else 5.0)
        speed = (torch.rand_like(rel) * 2 - 1) * 0.52
        target = rel.new_tensor([0, -1.29])
        normal = rel / rel.norm(dim=1, keepdim=True).clamp(min=0.03)
        straight = target - rel
        u = (
            -(rel * straight).sum(1, keepdim=True)
            / straight.square().sum(1, keepdim=True).clamp(min=0.001)
        ).clamp(0, 1)
        clearance = (rel + straight * u).norm(dim=1, keepdim=True)
        side = torch.where(rel[:, 0:1] > -0.09, 1.0, -1.0)
        tangent = torch.cat([normal[:, 1:2], -normal[:, 0:1]], 1) * side
        detour = (
            tangent * 0.54
            + normal * (0.99 - rel.norm(dim=1, keepdim=True)).clamp(-0.17, 0.92) * 2.1
        )
        direct = 1.65 * straight
        direct = direct / direct.norm(dim=1, keepdim=True).clamp(min=0.53) * 0.53
        mix = ((0.91 - clearance) / 0.22).clamp(0, 1)
        desired = (1 - mix) * direct + mix * detour - 0.45 * speed
        prediction = net.approach(torch.cat((rel / 3, speed), 1))
        loss = F.mse_loss(prediction, desired)
        opt.zero_grad()
        loss.backward()
        opt.step()


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    dev = args.device
    x, y = tensor_data(args.train, dev)
    val = tensor_data(args.validation, dev)
    net = WheelNet().to(dev)
    # Short blind trajectories supervise turning in place. After a full unsuccessful
    # sweep, the expert also moves to the open inspection aisle for a fresh viewpoint.
    opt = torch.optim.Adam(net.explore.parameters(), lr=0.004)
    for _ in range(650):
        xy = torch.rand(256, 2, device=dev) * 2 - 1
        visited = torch.randint(2, (len(xy), 1), device=dev).float()
        desired = (torch.tensor([-0.7, -2.55], device=dev) - xy * 5) * 1.5
        desired = desired / desired.norm(dim=1, keepdim=True).clamp(min=0.35) * 0.35
        demo = torch.cat((desired * visited, torch.full_like(visited, -0.72)), 1)
        prediction = net.explore(torch.cat((xy, visited), 1))
        loss = F.mse_loss(prediction, demo)
        opt.zero_grad()
        loss.backward()
        opt.step()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    train_approach(net, dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    yy, xx = torch.meshgrid(
        torch.arange(x.shape[2] // 2, device=dev) * 2,
        torch.arange(x.shape[3] // 2, device=dev) * 2,
        indexing="ij",
    )
    best = -1e9
    for epoch in range(args.epochs):
        net.train()
        for ids in torch.randperm(len(x), device=dev).split(24):
            image = x[ids].float() / 255
            center = y[ids].clone()
            visible = center[:, 0] >= 0
            if torch.rand(()) < 0.5:
                image = image.flip([-1])
                center[:, 0] = image.shape[-1] - 1 - center[:, 0]
            image = (
                image * (0.88 + 0.24 * torch.rand(len(image), 1, 1, 1, device=dev))
                + 0.025 * (torch.rand(len(image), 1, 1, 1, device=dev) - 0.5)
            ).clamp(0, 1)
            out = net(image)
            dx = center[:, 0, None, None] - xx
            dy = center[:, 1, None, None] - yy
            r2 = dx.square() + dy.square()
            pos = torch.exp(-r2 / 8) * visible[:, None, None]
            logits = out[:, 0]
            near = (r2 <= 16) & visible[:, None, None]
            neg = F.softplus(logits) * (1 - pos) ** 4
            heat = (
                (F.softplus(-logits) * pos).sum() / pos.sum().clamp(min=1)
                + neg.flatten(1).topk(20).values.mean()
                + neg.mean() * 0.2
            )
            offset = F.smooth_l1_loss(
                out[:, 1], dx, reduction="none"
            ) + F.smooth_l1_loss(out[:, 2], dy, reduction="none")
            loss = heat + 0.18 * (offset * near).sum() / near.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 3 == 0 or epoch + 1 == args.epochs:
            tp, n, fp, bg = evaluate(net, val)
            metric = tp / max(1, n) - 2 * fp / max(1, bg)
            print(
                f"epoch {epoch + 1}: {tp}/{n} localized within 4 px, {fp}/{bg} false positives",
                flush=True,
            )
            if metric > best:
                best = metric
                weights = {
                    k: v.detach().cpu().numpy() for k, v in net.state_dict().items()
                }
                temp = args.output.with_suffix(".tmp.npz")
                np.savez_compressed(temp, **weights)
                temp.replace(args.output)
        if epoch + 1 in (args.epochs // 2, int(args.epochs * 0.8)):
            for group in opt.param_groups:
                group["lr"] *= 0.45


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--validation", required=True, type=Path)
    p.add_argument("--output", type=Path, default=CHECKPOINT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=451)
    train(p.parse_args())
