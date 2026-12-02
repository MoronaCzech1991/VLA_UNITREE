"""Whole-body simulated G1 policy with frozen SmolVLA features and a learned motor head."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from box_colors import box_request
from walking_delivery import STAND, WEIGHTS

ROOT = Path(__file__).parent
ADAPTER = ROOT / "policies/g1_smolvla/control.npz"
BASE_ID = "lerobot/smolvla_base"
PROCESSOR_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_PERIOD = 10
VISION_DIM = 128
LANG_DIM = 96


class Encoder:
    """Load the original robotics checkpoint before selecting its vision/language encoders."""

    def __init__(self, device, base=BASE_ID, processor=PROCESSOR_ID):
        import json

        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.smolvlm.modeling_smolvlm import SmolVLMModel

        base_revision = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
        proc_revision = "4cde9d208e19519c36917aa170fffc7e381aa0ad"

        def base_file(name):
            if Path(base).is_dir():
                return Path(base) / name
            return hf_hub_download(str(base), name, revision=base_revision)

        with open(base_file("config.json"), encoding="utf-8") as file:
            depth = json.load(file)["num_vlm_layers"]
        revision = None if Path(processor).is_dir() else proc_revision
        config = AutoConfig.from_pretrained(str(processor), revision=revision)
        config.text_config.num_hidden_layers = depth
        if getattr(config.text_config, "layer_types", None):
            config.text_config.layer_types = config.text_config.layer_types[:depth]
        self.tokenizer = AutoTokenizer.from_pretrained(str(processor), revision=revision)
        self.device = torch.device(device)
        self.encoder = SmolVLMModel(config)
        # Read only encoder parameters. The pretraining embodiment's motor expert is replaced.
        prefix = "model.vlm_with_expert.vlm.model."
        with safe_open(str(base_file("model.safetensors")), framework="pt") as f:
            names = f.keys()
            state = {k[len(prefix) :]: f.get_tensor(k) for k in names if k.startswith(prefix)}
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.eval().requires_grad_(False)
        self.encoder.to(device=self.device, dtype=torch.float32)
        self.text_cache = {}

    @torch.inference_mode()
    def vision(self, rgb):
        x = torch.as_tensor(np.asarray(rgb).copy(), device=self.device).float().permute(0, 3, 1, 2)
        x = F.interpolate(x / 127.5 - 1, (64, 64), mode="bilinear", align_corners=False)
        v = (
            self.encoder.connector(self.encoder.vision_model(pixel_values=x).last_hidden_state)
            .float()
            .flatten(1)
        )
        return F.adaptive_avg_pool1d(v[:, None], VISION_DIM)[:, 0]

    @torch.inference_mode()
    def language(self, prompt):
        if prompt not in self.text_cache:
            ids = self.tokenizer(
                prompt.strip(), return_tensors="pt", truncation=True, max_length=64
            )
            ids = {k: v.to(self.device) for k, v in ids.items()}
            out = self.encoder.text_model(
                input_ids=ids["input_ids"], attention_mask=ids["attention_mask"], use_cache=False
            )
            last = out.last_hidden_state[:, -1].float()
            self.text_cache[prompt] = F.adaptive_avg_pool1d(last[:, None], LANG_DIM)[:, 0]
        return self.text_cache[prompt]


def proprio(motor):
    d = motor.data
    torso = motor.model.body("pelvis").id
    body_vel = d.qvel[motor.model.jnt_dofadr[motor.model.actuator_trnid[motor.act, 0]]]
    phase = 2 * math.pi * d.time / 0.8
    return np.asarray(
        [
            *motor.state(),
            *d.qvel[:6],
            *d.qpos[:3],
            *d.xmat[torso],
            *body_vel,
            math.sin(phase),
            math.cos(phase),
            bool(motor.held),
            motor.wheel.carried,
            d.eq_active[motor.wheel.fastener],
        ],
        np.float32,
    )


def color_features(rgb):
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    xx = np.linspace(-1, 1, r.shape[1])
    yy = np.linspace(-1, 1, r.shape[0])
    features = []
    for mask in (
        (b > 100) & (b > r * 2.8) & (b > g * 2.6),
        (r > 110) & (r > 1.8 * g) & (r > 2.8 * b),
    ):
        n = mask.sum()
        features.extend(
            (
                min(n / 15, 1),
                (mask.sum(0) * xx).sum() / max(1, n),
                (mask.sum(1) * yy).sum() / max(1, n),
            )
        )
    return np.array(features, np.float32)


class WholeBodyPolicy:
    """Learned intent, upper-body motor output and pretrained neural gait decoder."""

    def __init__(self, device, encoder, adapter=None):
        self.encoder, self.device = encoder, device
        with np.load(adapter or ADAPTER, allow_pickle=False) as w:
            if w["format"].item() not in (2, 3, 4):
                raise ValueError("Incompatible whole-body motor weights")
            self.n = len(w["goals"])
            self.decision = nn.Sequential(
                nn.Linear(len(w["dm"]) + self.n + 1, 112), nn.SiLU(), nn.Linear(112, self.n)
            )
            self.motor = nn.Sequential(
                nn.Linear(len(w["am"]) + self.n + 5, 192),
                nn.SiLU(),
                nn.Linear(192, 192),
                nn.SiLU(),
                nn.Linear(192, 19),
            )
            for name in ("decision", "motor"):
                layer = getattr(self, name)
                layer.load_state_dict(
                    {k: torch.from_numpy(w[name + "." + k]) for k in layer.state_dict()}
                )
                layer.eval().to(device)
            for name in ("dm", "ds", "am", "asc", "ym", "ys", "goals", "horizons"):
                setattr(self, name, torch.as_tensor(w[name], device=device))
            self.prior = torch.as_tensor(
                w["prior"] if "prior" in w else np.zeros((self.n + 1, self.n), np.float32),
                device=device,
            )
            self.drive = torch.as_tensor(w["drive"], device=device) if "drive" in w else None
            self.color_appearance = self.tensor(w["color_appearance"]) if "color_appearance" in w else None
            self.color_camera = None
            if w["format"].item() == 4:
                self.color_camera = (
                    torch.as_tensor(w["color_pixels"], device=device),
                    torch.as_tensor(w["color_calibration"], device=device),
                )
            self.visual_choices = {}
            if "visual_pairs" in w:
                for pair, row in zip(w["visual_pairs"], w["visual_weights"]):
                    choice = (tuple(map(int, pair)), torch.as_tensor(row, device=device))
                    for index in pair:
                        self.visual_choices[int(index)] = choice
        self.legs = torch.jit.load(str(WEIGHTS), map_location=device).eval()
        self.stand = torch.as_tensor(STAND, dtype=torch.float32, device=device)
        self.reset()

    def match_rendered_color(self, pixels, query):
        """Compare learned lit and shaded appearances with both live camera regions."""
        if self.color_appearance is None:
            return None
        table = self.color_appearance
        coord = query * (table.shape[1] - 1)
        lo = coord.long().clamp(max=table.shape[1] - 2)
        channels = torch.arange(3, device=query.device)
        low = table[:, lo, :, channels].permute(1, 2, 0)
        high = table[:, lo + 1, :, channels].permute(1, 2, 0)
        shades = torch.lerp(low, high, coord - lo)
        errors = (pixels[:, :, None, :] - shades[:, None, :, :]).norm(dim=-1).amin(dim=2)
        # Require a patch on one bench and a clear lead over the other bench.
        votes = (errors <= 0.065).float().mean(dim=1)
        best = int(votes.argmax().item())
        if votes[best] >= 0.22 and votes[best] - votes[1 - best] >= 0.17:
            return best
        return None

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def reset(self):
        self.legs.reset_memory()
        self.leg_last = self.tensor(np.zeros(12))
        self.speed = self.tensor([0.0, 0.0])
        self.new_instruction()

    def new_instruction(self):
        self.stop_reason = None
        self.command_head = None
        self.idle_pose = None
        self.mode = self.n
        self.t = 0
        self.count = 0
        self.remaining = 0

    def begin_command(self, command_head, intent, payload):
        """Restart the task decoder while preserving the current gait and joints."""
        self.new_instruction()
        self.command_head = command_head
        self.task_index = command_head.names.index(intent)
        self.payload = payload
        self.stage_name = "Starting"

    @torch.inference_mode()
    def idle(self, state, last):
        st = self.tensor(state)
        rot = st[40:49].reshape(3, 3)
        if self.idle_pose is None:
            self.idle_pose = (st[37:39].clone(), rot[:2, 0].clone())
        xy, heading = self.idle_pose
        self.speed = 0.85 * self.speed + 0.15 * st[31:33]
        velocity = 1.65 * (xy - st[37:39]) - 0.58 * self.speed
        return self.leg_targets(st, velocity, heading, self.tensor(last[12:]))

    @property
    def needs_image(self):
        return self.count % VLM_PERIOD == 0 or self.remaining <= 0

    @torch.inference_mode()
    def action(self, rgb, state, last, prompt):
        if self.needs_image:
            self.visual = torch.cat(
                [self.encoder.vision(rgb[None])[0], self.tensor(color_features(rgb))]
            )
        self.count += 1
        st = self.tensor(state)
        z = torch.cat([st, self.visual, self.tensor(last)])
        if self.remaining <= 0:
            intent, color = box_request(prompt) if self.color_camera else (prompt, None)
            lang = self.encoder.language(intent)[0]
            x = ((torch.cat([z, lang]) - self.dm) / self.ds).clamp(-5, 5)
            previous = F.one_hot(torch.tensor(self.mode, device=self.device), self.n + 1)
            logits = self.decision(torch.cat((x, 6 * previous))) + self.prior[self.mode]
            if self.command_head is not None:
                head = self.command_head
                evidence = (head.entry(self.task_index, self.payload, st) if self.mode == self.n
                            else head.transitions[self.task_index, self.mode])
                if not evidence.any():
                    self.stop_reason = "This movement was not demonstrated from the current grasp."
                    return None
                logits = logits.masked_fill(evidence == 0, -torch.inf)
            self.mode = logits.argmax().item()
            if self.mode in self.visual_choices:
                # The movement family was selected by the VLA. Disambiguate its hand from live RGB.
                choices, weights = self.visual_choices[self.mode]
                if self.color_camera:
                    if color is None:
                        self.stop_reason = "Use an English color name, for example: Pick up the sky blue box."
                        return None
                    support, calibration = self.color_camera
                    pixels = self.tensor(rgb.copy()).reshape(-1, 3) / 255.0
                    levels = self.tensor([0.2, 0.5, 0.8, 0.93])
                    pooled = torch.quantile(pixels[support], levels, dim=1).transpose(0, 1).reshape(2, -1)
                    features = torch.cat((pooled, pooled.square(), torch.ones_like(pooled[:, :1])), 1)
                    # Compare the requested RGB against colors estimated from the current head image.
                    estimates = torch.einsum("ai,aic->ac", features, calibration).clamp(0, 1)
                    query = self.tensor(color)
                    distances = (estimates - query).norm(dim=1)
                    nearest = int(distances.argmin().item())
                    if distances[nearest] > 0.19 or abs(distances[0] - distances[1]) < 0.045:
                        nearest = self.match_rendered_color(pixels[support], query)
                        if nearest is None:
                            self.stop_reason = "No clear match for that box color in the head camera"
                            return None
                    self.mode = choices[nearest]
                else:
                    score = weights[:-1] @ self.visual[-6:] + weights[-1]
                    self.mode = choices[int((score > 0).item())]
            if self.mode == self.n - 1:
                return None
            self.t = 0
            self.duration = max(1, int(self.horizons[self.mode].item()))
            self.remaining = self.duration
            if self.command_head is not None:
                self.stage_name = self.command_head.labels[self.mode].removesuffix("L").removesuffix("R")
        self.t += 1
        self.remaining -= 1
        # A follow-up may start across the hall. Preserve the demonstrated steering
        # until the chassis reaches the learned destination before starting the grasp.
        if self.command_head is not None and self.command_head.travel[self.mode] and not self.remaining:
            goal = self.goals[self.mode]
            direction = st[40:49].reshape(3, 3)[:2, 0]
            if ((goal[:2] - st[37:39]).norm() > 0.12 or
                    torch.dot(goal[2:], direction) < 0.985):
                self.remaining = 1
        phase = min(self.t / self.duration, 1.0)
        phi = self.tensor(
            [
                phase,
                phase**2,
                math.sin(phase * math.pi),
                math.cos(phase * math.pi),
                math.sin(phase * 2 * math.pi),
            ]
        )
        code = F.one_hot(torch.tensor(self.mode, device=self.device), self.n)
        arm = (
            self.motor(
                torch.cat((0.10 * ((z - self.am) / self.asc).clamp(-5, 5), 6 * code, 4 * phi))
            )
            * self.ys
            + self.ym
        )
        # The VLA-selected tracking reference conditions a recurrent neural leg head.
        # Its feedback uses odometry and the IMU at every physics control tick.
        self.speed = 0.85 * self.speed + 0.15 * st[31:33]
        if self.drive is not None:
            reference = torch.cat((st[37:39], self.speed, code)) @ self.drive
            v, heading = reference[:2], reference[2:]
        else:  # Existing motor checkpoints predate the learned steering head.
            goal = self.goals[self.mode]
            v = 1.65 * (goal[:2] - st[37:39]) - 0.58 * self.speed
            heading = goal[2:]
        return self.leg_targets(st, v, heading, arm)

    def leg_targets(self, st, v, heading, arm):
        rot = st[40:49].reshape(3, 3)
        yaw = torch.atan2(rot[1, 0], rot[0, 0])
        c, s = torch.cos(yaw), torch.sin(yaw)
        angle = torch.atan2(heading[1], heading[0]) - yaw
        angle = torch.atan2(torch.sin(angle), torch.cos(angle))
        cmd = torch.stack(
            (
                (c * v[0] + s * v[1]).clamp(-0.36, 0.55) * 2,
                (-s * v[0] + c * v[1]).clamp(-0.30, 0.30) * 2,
                (2 * angle).clamp(-0.85, 0.85) * 0.25,
            )
        )
        obs = torch.cat(
            (
                st[34:37] * 0.25,
                -rot[2],
                cmd,
                st[:12] - self.stand,
                st[49:61] * 0.05,
                self.leg_last,
                st[78:80],
            )
        )
        self.leg_last = self.legs(obs[None])[0]
        return torch.cat((self.stand + 0.25 * self.leg_last, arm)).cpu().numpy()
