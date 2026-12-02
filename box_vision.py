"""Language-conditioned box grounding over the G1's registered RGB and depth streams."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from teacher import HALF_BOX, INPUT_Z

WEIGHTS = Path(__file__).parent / "policies/g1_smolvla/box-search.npz"
TOP = INPUT_Z + 2 * HALF_BOX[2]


@lru_cache(maxsize=4)
def rays(h, w, fovy):
    v, u = np.indices((h, w), dtype=np.float32)
    f = h / (2 * np.tan(np.deg2rad(fovy / 2)))
    return np.stack(
        ((u - (w - 1) / 2) / f, ((h - 1) / 2 - v) / f, -np.ones_like(u)), -1
    )


def components(mask):
    """Eight-connected components of a sparse image mask, using horizontal runs."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return
    breaks = np.flatnonzero((rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1] + 1)) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(rows)]
    parents = list(range(len(starts)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    prev, current, last_row = [], [], -2
    for i, (start, end) in enumerate(zip(starts, ends)):
        y, left, right = rows[start], cols[start], cols[end - 1]
        if y != last_row:
            prev, current = (current if y == last_row + 1 else []), []
            last_row = y
        for a, b, j in prev:
            if a > right + 1:
                break
            if b >= left - 1:
                parents[root(j)] = root(i)
        current.append((left, right, i))
    groups = {}
    for i, (a, b) in enumerate(zip(starts, ends)):
        groups.setdefault(root(i), []).append(np.arange(a, b))
    for group in groups.values():
        idx = np.concatenate(group)
        if len(idx) >= 3:
            yield rows[idx], cols[idx]


def candidates(rgb, depth, camera):
    """Locate compact, raised surfaces using measured depth anywhere in the image."""
    h, w = depth.shape
    pos, rot, fovy = camera
    directions = rays(h, w, fovy)
    z = pos[2] + depth * (directions @ rot[2].astype(np.float32))
    mask = (np.abs(z - TOP) < 0.0032) & (depth > 0.22) & (depth < 5.2)
    result = []
    for v, u in components(mask):
        points = (directions[v, u] * depth[v, u, None]) @ rot.T + pos
        extent = np.ptp(points[:, :2], axis=0)
        if extent.max() > 0.17 or extent.max() < 0.018:
            continue
        xy = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
        pixel = np.array([u.mean(), v.mean()])
        if min(u.min(), v.min(), w - 1 - u.max(), h - 1 - v.max()) < 2:
            continue
        # Probe around the lid for its supporting surface. All samples are reprojected
        # into the measured depth image; the scene object list is never consulted.
        angle = np.arange(16) * (2 * np.pi / 16)
        ring = xy + 0.098 * np.stack((np.cos(angle), np.sin(angle)), 1)
        ring = (np.column_stack((ring, np.full(len(ring), INPUT_Z))) - pos) @ rot
        f = h / (2 * np.tan(np.deg2rad(fovy / 2)))
        uv = np.rint(
            ring[:, :2] / (-ring[:, 2:]) * [f, -f] + [(w - 1) / 2, (h - 1) / 2]
        ).astype(int)
        x, y = uv.T
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        table = np.abs(z[y[valid], x[valid]] - INPUT_Z) < 0.008
        support = np.count_nonzero(table) / len(ring)
        if support < 0.18:
            continue
        # The lid is flat and matte. Avoid mixed edge pixels when reading its paint.
        mid = np.linalg.norm((points[:, :2] - xy) / HALF_BOX[:2], axis=1) < 0.72
        colors = rgb[v[mid], u[mid]] if np.count_nonzero(mid) >= 2 else rgb[v, u]
        paint = np.quantile(colors, [0.25, 0.50, 0.75], axis=0).ravel() / 255.0
        reference = np.median(rgb[y[valid][table], x[valid][table]], axis=0) / 255.0
        shape = [*extent / 0.11, support, min(1.0, len(u) / 30), depth[v, u].mean() / 5]
        result.append((xy, pixel, np.float32([*paint, *reference, *shape])))
    return result


class BoxReader(nn.Module):
    """Predict surface paint and workpiece confidence from a candidate RGB-D patch."""

    def __init__(self):
        super().__init__()
        self.paint = nn.Sequential(
            nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 3)
        )
        self.shape = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, features):
        return self.paint(features[:, :12]), self.shape(features[:, 12:]).squeeze(1)


class BoxSearch:
    def __init__(self, device, weights=WEIGHTS):
        self.device = device
        self.reader = BoxReader().to(device).eval()
        with np.load(weights, allow_pickle=False) as archive:
            self.reader.load_state_dict(
                {k: torch.from_numpy(archive[k]) for k in archive}
            )
        self.reset()

    def reset(self):
        self.active = False
        self.xy = self.pixel = self.origin = self.rotation = None
        self.frames = self.missing = 0
        self.best_range = np.inf

    def begin(self, query):
        self.reset()
        self.query = np.asarray(query) if query is not None else None
        self.active = True

    @torch.inference_mode()
    def observe(self, rgb, depth, camera, state):
        patches = candidates(rgb, depth, camera)
        self.pixel = None
        if patches:
            features = torch.as_tensor(
                np.stack([v for _, _, v in patches]), device=self.device
            )
            colors, shape = self.reader(features)
            scores = (
                torch.cat((colors.clamp(0, 1), shape.sigmoid()[:, None]), 1)
                .cpu()
                .numpy()
            )
            options = []
            for (xy, pixel, _), row in zip(patches, scores):
                error = (
                    0.0 if self.query is None else np.linalg.norm(row[:3] - self.query)
                )
                if row[3] < 0.28 or error > 0.155:
                    continue
                if self.xy is None or np.linalg.norm(xy - self.xy) < 0.20:
                    options.append(
                        (
                            error
                            if self.query is not None
                            else np.linalg.norm(camera[0][:2] - xy),
                            xy,
                            pixel,
                        )
                    )
            if options:
                _, xy, pixel = min(options, key=lambda item: item[0])
                dist = np.linalg.norm(camera[0][:2] - xy)
                self.pixel = pixel / [rgb.shape[1], rgb.shape[0]]
                self.missing = 0
                self.frames += 1
                self.xy = (
                    xy
                    if self.xy is None
                    else self.xy
                    + (xy - self.xy) * (0.45 if dist < self.best_range + 0.15 else 0.12)
                )
                self.best_range = min(dist, self.best_range)
                if self.frames >= 3:
                    if self.rotation is None:
                        direction = self.xy - state[37:39]
                        body = state[40:49].reshape(3, 3)
                        self.hand = 0 if direction @ body[:2, 1] >= 0 else 1
                        offset = np.array([0.35, 0.28 if self.hand == 0 else -0.28])
                        yaw = np.arctan2(direction[1], direction[0]) - np.arctan2(
                            offset[1], offset[0]
                        )
                        self.rotation = self.tensor(
                            [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
                        )
                        self.offset = self.rotation @ self.tensor(offset)
                    self.origin = self.tensor(self.xy) - self.offset
                    self.active = False
                return
        if (
            self.rotation is not None
            and np.linalg.norm(camera[0][:2] - self.xy) < 1.35
            and self.track_lid(depth, camera)
        ):
            return
        self.missing += 1
        if self.rotation is None:
            self.xy = None
            self.frames = 0

    def track_lid(self, depth, camera):
        """Refine a confirmed object's position from its near-field depth silhouette."""
        pos, rot, fovy = camera
        h, w = depth.shape
        # Crop around the last *observed* position, projecting a physical 20 cm window.
        cam_point = (np.array([*self.xy, TOP]) - pos) @ rot
        if cam_point[2] >= -0.15:
            return False
        focal = h / (2 * np.tan(np.deg2rad(fovy / 2)))
        scale = focal / -cam_point[2]
        u, v = cam_point[:2] * [scale, -scale] + [(w - 1) / 2, (h - 1) / 2]
        radius = int(np.ceil(0.135 * scale)) + 3
        left, right = max(0, int(u) - radius), min(w, int(u) + radius + 1)
        top, bottom = max(0, int(v) - radius), min(h, int(v) + radius + 1)
        if left >= right or top >= bottom:
            return False
        dirs = rays(h, w, fovy)[top:bottom, left:right]
        points = (dirs * depth[top:bottom, left:right, None]) @ rot.T + pos
        mask = (np.abs(points[:, :, 2] - TOP) < 0.006) & (
            np.linalg.norm(points[:, :, :2] - self.xy, axis=2) < 0.115
        )
        ys, xs = np.nonzero(mask)
        if len(ys) < 12:
            return False
        edges = np.quantile(points[ys, xs, :2], [0.01, 0.99], axis=0)
        extent = edges[1] - edges[0]
        if np.any(extent < 0.043) or np.any(extent > 0.15):
            return False
        center = edges.mean(axis=0)
        if np.linalg.norm(center - self.xy) > 0.073:
            return False
        # A cropped lid confirms visibility but its apparent center is biased
        # toward the inside of the frame. Retain the last full-view measurement.
        clipped = (
            left + xs.min() <= 1
            or left + xs.max() >= w - 2
            or top + ys.min() <= 1
            or top + ys.max() >= h - 2
        )
        if not clipped and extent.min() >= 0.072:
            self.xy += 0.45 * (center - self.xy)
            self.origin = self.tensor(self.xy) - self.offset
        self.pixel = np.array([(left + xs.mean()) / w, (top + ys.mean()) / h])
        self.best_range = min(self.best_range, np.linalg.norm(pos[:2] - self.xy))
        self.missing = 0
        return True

    def tensor(self, values):
        return torch.as_tensor(values, device=self.device, dtype=torch.float32)
