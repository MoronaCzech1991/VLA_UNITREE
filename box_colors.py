"""Color descriptions for the factory boxes. Scene colors and requested colors are independent."""

from functools import lru_cache
import re

import numpy as np
from PIL import ImageColor

from teacher import COLORS


def parse_color(value):
    """CSS color names (including spaced names), six-digit hex or rgb(r,g,b)."""
    rgb = np.asarray(ImageColor.getrgb(value.casefold().replace(" ", "")), dtype=np.float32)
    if rgb.shape != (3,) or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError(f"Expected an opaque RGB color: {value}")
    return rgb / 255


def color_hex(rgb):
    return "#" + "".join(f"{v:02X}" for v in np.rint(np.clip(rgb, 0, 1) * 255).astype(int))


def assign_colors(model, rng, specified=None):
    if specified:
        palette = np.stack([parse_color(s) for s in specified])
        if palette.shape != (2, 3):
            raise ValueError("Choose two opaque RGB colors for the boxes.")
    else:
        palette = rng.integers(0, 256, (2, 3)) / 255.0
        while np.linalg.norm(palette[0] - palette[1]) < 0.30:
            palette[1] = rng.integers(0, 256, 3) / 255.0
    for name, rgb in zip(COLORS, palette):
        model.geom_rgba[model.body(name).geomadr.item(), :3] = rgb
    return tuple(map(color_hex, palette))


@lru_cache(maxsize=128)
def box_request(text):
    """Encode the box adjective as RGB while retaining the rest of the user's instruction."""
    for noun in re.finditer(r"\bbox(?:es)?\b", text, re.I):
        before = text[:noun.start()].rstrip()
        # Prefer the longest valid color suffix, e.g. "light sky blue".
        tokens = list(re.finditer(r"#[\da-fA-F]{3,8}\b|rgb\([^()]+\)|[\w-]+", before, re.I))
        for token in tokens[-4:]:
            name = before[token.start():]
            try:
                rgb = parse_color(name)
            except ValueError:
                continue
            if rgb.shape == (3,):
                return text[:token.start()] + "target " + text[noun.start():], tuple(rgb)
    return text, None
