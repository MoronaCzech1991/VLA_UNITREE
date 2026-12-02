"""Learn to read both pickup colors from the G1 camera using randomized MuJoCo materials."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from box_colors import assign_colors
from head_camera import onboard_rgb
from training.viewer import training_view
from teacher import COLORS, Physics, boxes, build, reset
from walking_delivery import Walker


def fit(args):
    model = build(args.assets, "assembly-line", walking=True)
    data = mj.MjData(model)
    dynamics = build(args.assets, physics_only=True, walking=True) if args.device == "cuda:0" else None
    physics = Physics(model, data, args.device, dynamics_model=dynamics, walking=True)
    walker = Walker(model, data, args.device)
    geom_ids = np.array([model.body(name).geomadr.item() for name in COLORS])
    q = np.array(list(boxes(model).values()))
    rng = np.random.default_rng(args.seed)
    frames, targets, masks = [], [], []
    with (training_view(model, data, args.show) as viewer,
          mj.Renderer(model, height=240, width=320) as renderer):
        for i in range(args.episodes):
            reset(model, data, rng)
            data.qpos[0] = -1.55
            physics.reset_episode()
            walker.reset()
            mj.mj_forward(model, data)
            hands = np.argsort(-data.qpos[q + 1])
            for tick in range(207):
                if not viewer.is_running():
                    raise SystemExit("Color data collection stopped by the user.")
                if tick % 5 == 0:
                    viewer.sync()
                if tick in (190, 194, 198, 202):
                    renderer.enable_segmentation_rendering()
                    seg = onboard_rgb(renderer, data)[2::5, 2::5]
                    renderer.disable_segmentation_rendering()
                    masks.append((seg[..., 0] == geom_ids[hands, None, None]) &
                                 (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM))
                    for sample in range(8):
                        if sample < 3:
                            assign_colors(model, rng)
                        elif sample < 6:
                            model.geom_rgba[geom_ids, :3] = rng.uniform(0, 1, (2, 3))
                        else:
                            # Include saturated channels and achromatic materials in camera calibration.
                            palette = rng.choice([0., 0.5, 1.], (2, 3))
                            model.geom_rgba[geom_ids, :3] = palette
                        targets.append(model.geom_rgba[geom_ids[hands], :3].copy())
                        frames.append(onboard_rgb(renderer, data)[2::5, 2::5])
                walker.drive((0, 0), 0)
                physics.step()
                mj.mj_forward(model, data)
    # Training-only segmentation supplies supervision for two spatial attention maps.
    # The policy sees RGB only. Prefer pixels consistently inside the box across placements.
    attention = np.mean(masks, axis=0) ** 16
    if np.any(attention.sum(axis=(1, 2)) == 0):
        raise ValueError("No visible pickup boxes in the G1 camera.")
    attention /= attention.sum(axis=(1, 2), keepdims=True)
    # Learn which pixels remain inside each box, then estimate albedo from several
    # brightness quantiles. The top and side faces can receive very different light.
    supports = np.stack([np.argsort(a.ravel())[-72:] for a in attention])
    frames = np.asarray(frames, np.float32).reshape(len(frames), -1, 3) / 255
    calibration = []
    for side in range(2):
        observed = np.quantile(frames[:, supports[side]], [0.2, 0.5, 0.8, 0.93], axis=1)
        observed = observed.transpose(1, 0, 2).reshape(len(frames), -1)
        features = np.column_stack((observed, observed**2, np.ones(len(observed))))
        calibration.append(np.linalg.lstsq(features, np.asarray(targets)[:, side], rcond=0.0002)[0])
    # Learn rendered shadow, side and top colors for each paint channel. This
    # forward camera model can confirm a named shade on a partly visible box.
    paint = np.asarray(targets)
    segmented = np.repeat(np.asarray(masks).reshape(-1, 2, frames.shape[1]), 8, axis=0)
    knots = np.linspace(0, 1, 33)
    appearances = np.empty((2, len(knots), 4, 3), dtype=np.float32)
    for side in range(2):
        visible = segmented[:, side].any(axis=1)
        levels = np.stack([np.quantile(frame[mask], [0.15, 0.4, 0.7, 0.90], axis=0)
                           for frame, mask in zip(frames[visible], segmented[visible, side])])
        for channel in range(3):
            values = paint[visible, side, channel]
            for k, knot in enumerate(knots):
                nearby = np.argsort(np.abs(values - knot))[:16]
                appearances[side, k, :, channel] = np.median(levels[nearby, :, channel], axis=0)
    with np.load(args.checkpoint, allow_pickle=False) as archive:
        weights = dict(archive)
    if weights.get("format", 0) < 3:
        raise ValueError("Train the G1 motor adapter before fitting the camera colors.")
    weights.update(format=4, color_pixels=supports.astype(np.int64),
                   color_calibration=np.asarray(calibration, np.float32), color_appearance=appearances)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("wb") as file:
        np.savez_compressed(file, **weights)
    print(f"Fitted camera color readout on {len(frames)} images; saved {args.output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--show", action="store_true", help="Display the camera calibration trials")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=810)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("Use at least two episodes for camera fitting.")
    fit(args)
