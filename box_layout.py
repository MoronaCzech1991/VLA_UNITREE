"""Mobile inspection pedestals and randomized workpiece placement in the factory aisle."""

import numpy as np

from teacher import HALF_BOX, INPUT_Z, boxes


AISLE_ENTRIES = np.array([[-1.55, 0.0], [-1.55, -0.65]])


def clear_approach(a, b):
    """Keep the other pedestal outside the approach corridor from the inspection aisle."""
    for start in AISLE_ENTRIES:
        paths = np.array([a, b]) - start
        near, far = sorted(paths, key=np.linalg.norm)
        fraction = np.clip(near @ far / (far @ far), 0.0, 1.0)
        if np.linalg.norm(near - far * fraction) < 0.82:
            return False
    return True


def scatter_boxes(model, data, rng):
    """Place two independent pedestals on clear aisle floor and put one box on each."""
    placed = []
    for index, q in enumerate(boxes(model).values()):
        while True:
            xy = rng.uniform((-4.55, -0.46), (1.90, 0.70))
            if np.min(np.linalg.norm(xy - AISLE_ENTRIES, axis=1)) < 0.90:
                continue
            if all(
                np.linalg.norm(xy - other) > 1.30 and clear_approach(xy, other)
                for other in placed
            ):
                break
        placed.append(xy)
        mocap = model.body(f"kitting_stand_{index}").mocapid.item()
        data.mocap_pos[mocap] = [*xy, 0]
        offset = rng.uniform((-0.055, -0.04), (0.055, 0.04))
        data.qpos[q : q + 3] = [*(xy + offset), INPUT_Z + HALF_BOX[2]]
        yaw = rng.uniform(-0.25, 0.25)
        data.qpos[q + 3 : q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
