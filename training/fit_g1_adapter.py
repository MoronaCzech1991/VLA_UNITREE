"""Fit motor and intent outputs from labeled G1 demonstrations and frozen SmolVLA features."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from g1_vla import ADAPTER, color_features
from training.prompts import EXAMPLES
from walking_delivery import expert_velocity


def load(p):
    trial = np.load(p.with_name(p.name.removesuffix(".features.npy") + ".npz"))
    vs = np.concatenate(
        [np.load(p), np.stack([color_features(rgb) for rgb in trial["rgb"]])], axis=1
    )
    act = trial["action"]
    s = trial["state"]
    stage = trial["stage"]
    prev = np.concatenate([act[:1], act[:-1]], axis=0)
    end = int(trial["end"])
    bound = [0, *list(np.where(stage[1:end] != stage[: end - 1])[0] + 1), end]
    side = "L" if np.max(act[:400, -2]) > 0.7 else "R"
    labels = [
        stage[i] + (side if "full" in p.name and 0 < j < 12 else "")
        for j, i in enumerate(bound[:-1])
    ]
    z = np.concatenate((s, vs[np.arange(len(s)) // 10], prev), axis=1)
    return z, act, trial["goal"], labels, bound, end


def visual_branches(data, codes):
    """Learn a balanced image classifier when the same precursor leads to either hand."""
    branches = {}
    for _, (z, _, _, labels, bounds, _) in data:
        for j, name in enumerate(labels):
            if (
                j and name.endswith(("L", "R"))
                and all(name[:-1] + side in codes for side in ("L", "R"))
            ):
                hand = int(name.endswith("R"))
                samples = branches.setdefault((labels[j - 1], name[:-1]), [[], []])
                # Six color-moment features from the robot camera immediately before the decision.
                samples[hand].extend(z[bounds[j] - 25 : bounds[j] + 1 : 5, -37:-31])
    pair, weights = [], []
    for (_, name), (left, right) in branches.items():
        if not left or not right:
            continue
        x = np.concatenate((left, right))
        x = np.column_stack((x, np.ones(len(x))))
        y = np.repeat([-1.0, 1.0], [len(left), len(right)])
        w = np.repeat([1 / len(left), 1 / len(right)], [len(left), len(right)])
        fit = np.linalg.solve((x.T * w) @ x + 0.02 * np.eye(x.shape[1]), x.T @ (w * y))
        pair.append([codes.index(name + "L"), codes.index(name + "R")])
        weights.append(fit)
    return {
        "visual_pairs": np.asarray(pair, np.int64).reshape(-1, 2),
        "visual_weights": np.asarray(weights, np.float32).reshape(-1, 7),
    }


def transition_bias(previous, following, classes):
    """Estimate a smoothed next-movement prior from the same labeled demonstrations."""
    counts = np.zeros((classes + 1, classes), np.float32)
    np.add.at(counts, (previous, following), 1)
    peak = counts.max(axis=1, keepdims=True)
    return np.log((counts + 1.0) / (peak + 1.0)).clip(-5.0, 0.0)


def fit_drive(data, codes):
    """Distill expert world-frame steering into a movement-conditioned velocity head."""
    inputs, outputs = [], []
    for _, (z, _, goal, labels, bounds, end) in data:
        features = np.zeros((end, 4 + len(codes)), np.float64)
        features[:, :2] = z[:end, 37:39]  # pelvis odometry
        speed = np.zeros(2)
        for i in range(end):
            speed = 0.85 * speed + 0.15 * z[i, 31:33]
            features[i, 2:4] = speed
        for label, a, b in zip(labels, bounds, bounds[1:]):
            features[a:b, 4 + codes.index(label)] = 1
        velocity = expert_velocity(goal[:end, :2], features[:, :2], features[:, 2:4])
        inputs.append(features)
        outputs.append(np.column_stack((velocity, goal[:end, 2:4])))
    return np.linalg.lstsq(np.concatenate(inputs), np.concatenate(outputs), rcond=None)[0].astype(np.float32)


def train(root, output, device):
    torch.set_num_threads(3)
    torch.manual_seed(430)
    lang = np.load(root / "lang.npz", allow_pickle=False)
    data = [(p, load(p)) for p in sorted(root.glob("*.features.npy"))]
    codes = sorted({x for p, (_, _, _, labels, _, _) in data for x in labels}) + ["done"]
    nc = len(codes)
    decx = []
    decy = []
    lastc = []
    armx = []
    armc = []
    phase = []
    armq = []
    goals = [[] for _ in codes]
    horizons = [[] for _ in codes]
    for p, (z, act, goal, labels, bounds, end) in data:
        for task, indices in (
            [("car", range(len(labels)))]
            if "car" in p.name
            else [("full", range(len(labels))), ("deliver", range(12)), ("pick", range(4))]
        ):
            if task in ("full", "car"):
                for j, label in enumerate(labels):
                    a, b = bounds[j : j + 2]
                    k = codes.index(label)
                    l = b - a
                    goals[k].append(goal[a])
                    horizons[k].append(l)
                    idx = np.arange(a, b)
                    armx.append(z[idx])
                    armc.extend([k] * l)
                    phase.extend((idx - a + 1) / l)
                    armq.append(act[idx, 12:])
            for prompt in EXAMPLES[task]:
                prev = nc
                for j in indices:
                    k = codes.index(labels[j])
                    i = bounds[j]
                    # At rest or after release, data may be sampled a few ticks later in deployment.
                    for offset in (0, 1, 3):
                        ix = min(i + offset, bounds[j + 1] - 1)
                        decx.append(np.r_[z[ix], lang[prompt]])
                        decy.append(k)
                        lastc.append(prev)
                    prev = k
                i = bounds[len(indices)]
                decx.append(np.r_[z[i], lang[prompt]])
                decy.append(nc - 1)
                lastc.append(prev)

    def stats(x):
        return x.mean(0), x.std(0).clip(0.025)

    def tr(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    def norm(x, m, sc):
        return np.clip((x - m) / sc, -5, 5)

    dx = np.array(decx, np.float32)
    dm, ds = stats(dx)
    oh = np.eye(nc + 1, dtype=np.float32)[lastc]
    dx = tr(np.c_[norm(dx, dm, ds), 6 * oh])
    dy = torch.tensor(decy, device=device)
    dec = nn.Sequential(nn.Linear(dx.shape[1], 112), nn.SiLU(), nn.Linear(112, nc)).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=0.0022)
    for ep in range(160):
        for ids in torch.randperm(len(dx), device=device).split(256):
            v = dx[ids] + torch.randn_like(dx[ids]) * 0.04
            # Vary robot posture and camera evidence independently during imitation.
            # The previous learned mode helps disambiguate identical poses before and after a grip.
            v[:, : len(dm) - 96] *= (torch.rand(len(ids), 1, device=device) > 0.25).float()
            loss = nn.functional.cross_entropy(dec(v), dy[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    print("DECISION ACC", float((dec(dx).argmax(1) == dy).float().mean()), flush=True)
    ax = np.concatenate(armx)
    am, asc = stats(ax)
    ay = np.concatenate(armq)
    ym, ys = stats(ay)
    # Phase provides local movement timing. Absolute targets avoid accumulating joint prediction errors.
    frac = np.array(phase, dtype=np.float32)[:, None]

    def phi(t):
        return np.c_[t, t * t, np.sin(t * np.pi), np.cos(t * np.pi), np.sin(t * 2 * np.pi)]

    features = tr(
        np.c_[0.10 * norm(ax, am, asc), 6 * np.eye(nc, dtype=np.float32)[armc], 4 * phi(frac)]
    )
    ay = tr((ay - ym) / ys)
    arm = nn.Sequential(
        nn.Linear(features.shape[1], 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, 19),
    ).to(device)
    opt = torch.optim.AdamW(arm.parameters(), lr=0.0014)
    ge = np.stack([np.median(v, axis=0) if v else [0, 0, 1, 0] for v in goals]).astype(np.float32)
    hs = np.array([np.median(v) if v else 1 for v in horizons]).astype(np.float32)
    for ep in range(95):
        for ix in torch.randperm(len(ay), device=device).split(384):
            v = features[ix].clone()
            n = ax.shape[1]
            # Retain feedback while preventing simple copying of the arms' previous command.
            v[:, :n] += torch.randn_like(v[:, :n]) * 0.07
            v[:, -(nc + 5 + 31) : -(nc + 5)] *= (torch.rand(len(ix), 1, device=device) > 0.55).float()
            v[:, 12:31] *= (torch.rand(len(ix), 1, device=device) > 0.35).float()
            loss = nn.functional.smooth_l1_loss(arm(v), ay[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    target = output
    target.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        target,
        format=3,
        **visual_branches(data, codes),
        prior=transition_bias(lastc, decy, nc),
        drive=fit_drive(data, codes),
        dm=dm,
        ds=ds,
        am=am,
        asc=asc,
        ym=ym,
        ys=ys,
        goals=ge,
        horizons=hs,
        **{"decision." + k: v.detach().cpu().numpy() for k, v in dec.state_dict().items()},
        **{"motor." + k: v.detach().cpu().numpy() for k, v in arm.state_dict().items()},
    )
    print("SAVED", ep, loss.item(), len(data), nc, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=ADAPTER)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    options = parser.parse_args()
    train(options.dataset, options.output, options.device)
