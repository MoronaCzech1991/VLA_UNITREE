"""Head-camera wheel localization and learned exploration for the G1 workcell."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CHECKPOINT = Path(__file__).parent / "policies/g1_smolvla/wheel-search.npz"
HEIGHT, WIDTH = 96, 128


def block(inputs, outputs, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            inputs, outputs, 3, stride, padding=dilation, dilation=dilation, bias=False
        ),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class WheelNet(nn.Module):
    """Predict loose-wheel center likelihood and subpixel offsets over the image."""

    def __init__(self):
        super().__init__()
        self.detail = block(3, 12, 2)
        self.mid = nn.Sequential(block(12, 20, 2), block(20, 20))
        self.context = nn.Sequential(
            block(20, 32, 2), block(32, 32), block(32, 32, dilation=2)
        )
        self.fuse = block(52, 24)
        self.readout = nn.Sequential(block(36, 16), nn.Conv2d(16, 3, 1))
        self.approach = nn.Sequential(
            nn.Linear(4, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 2)
        )
        self.explore = nn.Sequential(
            nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 3)
        )

    def forward(self, image):
        fine = self.detail(image)
        middle = self.mid(fine)
        coarse = self.context(middle)
        fused = self.fuse(
            torch.cat(
                [
                    middle,
                    F.interpolate(
                        coarse,
                        size=middle.shape[2:],
                        mode="bilinear",
                        align_corners=False,
                    ),
                ],
                1,
            )
        )
        return self.readout(
            torch.cat(
                [
                    fine,
                    F.interpolate(
                        fused, size=fine.shape[2:], mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )
        )

    @staticmethod
    def decode(output):
        heat = output[:, 0].flatten(1)
        level, index = heat.max(1)
        dxdy = output.flatten(2)[
            torch.arange(len(output), device=output.device), 1:, index
        ]
        center = torch.stack((index % output.shape[3], index // output.shape[3]), dim=1)
        return level.sigmoid(), (2 * center + dxdy)


def floor_position(pixel, camera, wheel_height=0.34):
    """Intersect the RGB ray with the upright tire-center plane using onboard calibration."""
    position, rotation, fovy = camera
    focal = HEIGHT / (2 * math.tan(math.radians(fovy) / 2))
    ray = rotation @ np.array(
        [
            (pixel[0] - (WIDTH - 1) / 2) / focal,
            ((HEIGHT - 1) / 2 - pixel[1]) / focal,
            -1.0,
        ]
    )
    if ray[2] >= -0.08:
        return None
    scale = (wheel_height - position[2]) / ray[2]
    return (position + scale * ray)[:2] if 0 < scale < 7 else None


class RimAlignment:
    """Refine a nearby neural detection against the tire outline in the same RGB image."""

    def __init__(self, device):
        def t(a):
            return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)

        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        self.rim = t(
            [
                [radius * np.cos(k), y, 0.34 + radius * np.sin(k)]
                for y, radius in [
                    (-0.103, 0.308),
                    (-0.082, 0.332),
                    (-0.060, 0.340),
                    (0.060, 0.340),
                    (0.082, 0.332),
                    (0.103, 0.308),
                ]
                for k in a
            ]
        )
        self.normal = t(
            [
                (np.cos(k), np.sin(k))
                for k in np.linspace(0, 2 * np.pi, 36, endpoint=False)
                if np.sin(k) < 0.72
            ]
        )
        self.offsets = t(
            [
                (x, y, 0)
                for x in np.linspace(-0.10, 0.10, 17)
                for y in np.linspace(-0.10, 0.10, 17)
            ]
        )
        self.prior = self.offsets[:, :2].norm(dim=1) * 0.13

    def refine(self, frame, camera, estimate):
        h, w = frame.shape[-2:]
        pos, rot, fovy = camera
        center = frame.new_tensor([*estimate, 0.0])
        cam = frame.new_tensor(pos)
        axes = frame.new_tensor(rot)
        focal = h / (2 * math.tan(math.radians(fovy) / 2))

        def project(world):
            v = (world - cam) @ axes
            return v[..., :2] * frame.new_tensor([focal, -focal]) / (
                -v[..., 2:3]
            ).clamp(min=0.1) + frame.new_tensor([(w - 1) / 2, (h - 1) / 2])

        shape = self.rim + center
        uv = project(shape)
        edges = shape[(uv @ self.normal.T).argmax(dim=0)]
        points = project(edges[None] + self.offsets[:, None])
        step = (h / 96) * 1.25
        samples = torch.stack(
            [points + d * step * self.normal for d in (-1.25, 0.95)], dim=2
        )
        valid = (
            ((samples >= 1) & (samples < frame.new_tensor([w - 2, h - 2])))
            .all(dim=-1)
            .all(dim=-1)
        )
        grid = (samples / frame.new_tensor([w - 1, h - 1]) * 2 - 1).reshape(
            1, len(self.offsets), -1, 2
        )
        shade = F.grid_sample(
            frame.mean(dim=1, keepdim=True) / 255.0, grid, align_corners=True
        )[0, 0].reshape(len(self.offsets), -1, 2)
        contrast = (shade[:, :, 1] - shade[:, :, 0]).clamp(0, 0.5)
        score = (contrast * valid).sum(1) / valid.sum(1).clamp(min=8) - self.prior
        best = score.argmax()
        if score[best].item() > 0.13:
            return estimate + self.offsets[best, :2].cpu().numpy()
        return estimate


class WheelSearch:
    def __init__(self, device, checkpoint=CHECKPOINT):
        self.device = device
        self.alignment = RimAlignment(device)
        self.net = WheelNet().to(device).eval()
        with np.load(checkpoint, allow_pickle=False) as archive:
            self.net.load_state_dict({k: torch.from_numpy(archive[k]) for k in archive})
        self.reset()

    def reset(self):
        self.pixel = None
        self.xy = None
        self.target = None
        self.candidates = []
        self.misses = 0
        self.weight = 0.0
        self.turn = 0.0
        self.previous_yaw = None
        self.searching = False

    def begin(self):
        self.reset()
        self.searching = True

    @torch.inference_mode()
    def observe(self, rgb, camera):
        image = (
            torch.as_tensor(np.ascontiguousarray(rgb), device=self.device)
            .permute(2, 0, 1)[None]
            .float()
        )
        frame = image
        image = (
            F.interpolate(
                image,
                (HEIGHT, WIDTH),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            / 255.0
        )
        score, pixel = self.net.decode(self.net(image))
        # Bring the full detection back in a single small transfer per camera frame.
        detection = torch.cat((score, pixel[0])).cpu().numpy()
        hit = floor_position(detection[1:], camera) if detection[0] >= 0.70 else None
        self.pixel = tuple(detection[1:]) if hit is not None else None
        if hit is not None and np.linalg.norm(camera[0][:2] - hit) < 3.1:
            hit = self.alignment.refine(frame, camera, hit)
        if hit is None or (
            self.xy is not None and np.linalg.norm(hit - self.xy) > 0.40
        ):
            self.pixel = None
            self.candidates.clear()
            if self.xy is not None:
                # A confirmed wheel may legitimately leave the bottom of the view as
                # the G1 closes its hands. The forearms also occlude the last meter.
                cam_pos, cam_rot, fovy = camera
                cam_point = (np.r_[self.xy, 0.34] - cam_pos) @ cam_rot
                depth = -cam_point[2]
                f = HEIGHT / (2 * math.tan(math.radians(fovy) / 2))
                in_view = (
                    np.linalg.norm(self.xy - cam_pos[:2]) > 1.0
                    and depth > 0.70
                    and abs(cam_point[0]) * f < (WIDTH / 2 - 9) * depth
                    and abs(cam_point[1]) * f < (HEIGHT / 2 - 10) * depth
                )
                self.misses = self.misses + 1 if in_view else 0
                if self.misses >= 7:
                    self.begin()
                    return True
            return False
        self.misses = 0
        if self.xy is None:
            if self.candidates and np.linalg.norm(hit - self.candidates[-1]) > 0.35:
                self.candidates.clear()
            self.candidates.append(hit)
            if len(self.candidates) < 3:
                return False
            self.xy = np.median(self.candidates, axis=0)
        distance = np.linalg.norm(camera[0][:2] - hit)
        weight = 1 / max(0.5, distance) ** 4
        self.xy += (hit - self.xy) * weight / (self.weight + weight)
        self.weight = min(3.0, 0.78 * self.weight + weight)
        self.target = torch.as_tensor(self.xy, dtype=torch.float32, device=self.device)
        return False

    def approach_velocity(self, relative, speed):
        inputs = torch.cat((relative.clamp(-5, 5) / 3, speed.clamp(-1, 1)))
        return self.net.approach(inputs)

    def steering(self, state, yaw):
        if self.previous_yaw is not None:
            delta = yaw - self.previous_yaw
            self.turn -= math.atan2(math.sin(delta), math.cos(delta))
        self.previous_yaw = yaw
        visited = float(self.turn >= 2 * math.pi)
        inputs = torch.cat((state[37:39] / 5, state.new_tensor([visited])))
        vx, vy, turn = self.net.explore(inputs).unbind()
        angle = turn + yaw
        return torch.stack((vx, vy)), torch.stack((angle.cos(), angle.sin()))
