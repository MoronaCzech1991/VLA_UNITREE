"""English color names for the operator and floating-point paint colors for MuJoCo."""

import re
from functools import lru_cache

import numpy as np
from PIL import ImageColor

from teacher import COLORS

# Sample a readable neighborhood first, then vary the actual paint within it.
# The command parser also accepts English color names outside this sampler.
RANDOM_NAMES = (
    "red",
    "crimson",
    "coral",
    "salmon",
    "orange",
    "gold",
    "yellow",
    "mustard",
    "khaki",
    "tan",
    "beige",
    "brown",
    "chocolate",
    "maroon",
    "olive",
    "lime",
    "green",
    "forest green",
    "mint green",
    "teal",
    "turquoise",
    "sky blue",
    "steel blue",
    "blue",
    "navy blue",
    "indigo",
    "purple",
    "violet",
    "lavender",
    "magenta",
    "pink",
    "rose",
    "black",
    "charcoal",
    "gray",
    "silver",
    "white",
)
COMMON = {
    "mustard": (210, 165, 38),
    "mintgreen": (152, 238, 181),
    "navyblue": (0, 0, 128),
    "rose": (223, 81, 115),
    "charcoal": (54, 59, 64),
    "cream": (255, 246, 213),
    "burgundy": (128, 0, 32),
    "rust": (177, 69, 32),
}


def color_name(value):
    name = " ".join(value.lower().strip().replace("-", " ").split())
    if not re.fullmatch(r"[a-z]+(?: [a-z]+)*", name):
        raise ValueError("Use an English color name such as blue or sky blue.")
    return name


def parse_color(value):
    key = color_name(value).replace(" ", "")
    rgb = COMMON.get(key)
    if rgb is None:
        try:
            rgb = ImageColor.getrgb(key)
        except ValueError:
            raise ValueError(
                f"Unknown color name '{value}'. Try blue, coral or sky blue."
            ) from None
    return np.asarray(rgb, dtype=np.float32) / 255


def color_hex(rgb):
    return "#" + "".join(
        f"{v:02x}" for v in np.rint(np.clip(rgb, 0, 1) * 255).astype(int)
    )


def assign_colors(model, rng, specified=None):
    if specified:
        names = tuple(map(color_name, specified))
        palette = np.stack([parse_color(s) for s in names])
    else:
        while True:
            names = tuple(str(s) for s in rng.choice(RANDOM_NAMES, 2, replace=False))
            anchors = np.stack([parse_color(s) for s in names])
            if np.linalg.norm(anchors[0] - anchors[1]) >= 0.38:
                break
        palette = np.clip(anchors + rng.uniform(-0.027, 0.027, (2, 3)), 0, 1)
    for name, rgb in zip(COLORS, palette, strict=True):
        model.geom_rgba[model.body(name).geomadr.item(), :3] = rgb
    return names


@lru_cache(maxsize=128)
def box_request(text):
    """Match the longest English color adjective immediately before 'box'."""
    for noun in re.finditer(r"\bbox(?:es)?\b", text, re.IGNORECASE):
        before = text[: noun.start()].rstrip()
        for token in list(re.finditer(r"\b[a-z][a-z-]*\b", before, re.IGNORECASE))[-4:]:
            try:
                rgb = parse_color(before[token.start() :])
            except ValueError:
                continue
            return text[: token.start()] + "target " + text[noun.start() :], tuple(rgb)
    return text, None
