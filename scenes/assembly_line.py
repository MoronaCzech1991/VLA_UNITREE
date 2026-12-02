"""Static scenery for the G1 final-assembly station. Dimensions are in metres."""

import itertools
from collections import defaultdict
from math import cos, pi, sin, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

# Reuse one mesh per material in each repeated module. Only the task floor,
# benches and boxes need to participate in the physics collision broadphase.
COLORS = {
    "porcelain": (0.83, 0.85, 0.83),
    "aluminum": (0.62, 0.68, 0.69),
    "frame": (0.27, 0.33, 0.35),
    "graphite": (0.11, 0.14, 0.15),
    "rubber": (0.075, 0.082, 0.087),
    "rotor": (0.49, 0.52, 0.54),
    "caliper": (0.47, 0.19, 0.105),
    "tread": (0.038, 0.042, 0.046),
    "seat": (0.18, 0.21, 0.22),
    "glass": (0.15, 0.235, 0.26),
    "glazing": (0.30, 0.45, 0.50),
    "side_glazing": (0.15, 0.25, 0.29),
    "panoramic": (0.09, 0.15, 0.17),
    "glint": (0.28, 0.385, 0.40),
    "daylight": (0.76, 0.89, 0.91),
    "ice": (0.80, 0.85, 0.88),
    "petrol": (0.12, 0.36, 0.44),
    "silverblue": (0.50, 0.62, 0.69),
    "inspection_glint": (0.37, 0.46, 0.48),
    "window_light": (0.245, 0.351, 0.382),
    "pine": (0.084, 0.206, 0.198),
    "champagne": (0.53, 0.45, 0.29),
    "copper": (0.79, 0.29, 0.095),
    "slate": (0.28, 0.36, 0.42),
    "alloy": (0.74, 0.78, 0.79),
    "lens": (0.78, 0.93, 0.97),
    "red": (0.68, 0.064, 0.035),
    "cyan": (0.08, 0.39, 0.56),
    "amber": (0.92, 0.63, 0.14),
    "mint": (0.23, 0.79, 0.58),
    "bins": (0.11, 0.33, 0.49),
    "deck": (0.55, 0.54, 0.49),
    "lane": (0.35, 0.39, 0.40),
    "joint": (0.29, 0.32, 0.33),
    "paper": (0.85, 0.83, 0.72),
    "lamp": (0.96, 0.98, 1),
}
BAYS = (-15, -9, -3, 3, 9, 15)
LINE_Y = 3.2


def values(numbers):
    return " ".join(f"{n:.6g}" for n in numbers)


def element(node, tag, **attrs):
    return ET.SubElement(
        node,
        tag,
        {
            k: v if isinstance(v, str) else values(np.atleast_1d(v))
            for k, v in attrs.items()
        },
    )


class Part:
    """Flat-shaded polygon batches. Faces have explicit hard-edge normals."""

    def __init__(self):
        self.surfaces = defaultdict(lambda: ([], [], []))

    def face(self, mat, points):
        vertices, normals, triangles = self.surfaces[mat]
        pts = np.asarray(points, dtype=float)
        normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        length = np.linalg.norm(normal)
        if length < 1e-10:
            return
        start = len(vertices)
        vertices.extend(pts)
        normals.extend([normal / length] * len(pts))
        triangles.extend(
            (start, start + i, start + i + 1) for i in range(1, len(pts) - 1)
        )

    def loft(self, mat, rings):
        # Ordered rings progress in the direction of their outward end normal.
        self.face(mat, rings[0][::-1])
        for a, b in itertools.pairwise(rings):
            for i in range(len(a)):
                j = (i + 1) % len(a)
                self.face(mat, (a[i], a[j], b[j], b[i]))
        self.face(mat, rings[-1])

    def smooth_strip(self, mat, rows):
        """Share interpolated normals over a curved stamping, up to its panel seams."""
        grid = np.asarray(rows)
        normal = np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-10)
        vertices, normals, faces = self.surfaces[mat]
        width = grid.shape[1]
        first = len(vertices)
        vertices.extend(grid.reshape(-1, 3))
        normals.extend(normal.reshape(-1, 3))
        for r in range(len(grid) - 1):
            for c in range(width - 1):
                a = first + r * width + c
                faces.extend(((a, a + 1, a + width + 1), (a, a + width + 1, a + width)))

    def box(self, mat, center, size):
        x, y, z = center
        dx, dy, dz = np.asarray(size) / 2
        ring = [(x - dx, y - dy), (x + dx, y - dy), (x + dx, y + dy), (x - dx, y + dy)]
        self.loft(mat, [[(a, b, h) for a, b in ring] for h in (z - dz, z + dz)])

    def bar(self, mat, a, b, width, depth=None, sides=4):
        # Rectangular struts or round tubing between two arbitrary endpoints.
        a, b = np.asarray(a), np.asarray(b)
        axis = b - a
        axis = axis / np.linalg.norm(axis)
        ref = (0, 0, 1) if abs(axis[2]) < 0.95 else (1, 0, 0)
        u = np.cross(ref, axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        if sides == 4:
            half_u, half_v = width / 2, (depth if depth is not None else width) / 2
            offsets = [
                i * half_u * u + j * half_v * v
                for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        else:
            offsets = [
                (u * cos(2 * pi * i / sides) + v * sin(2 * pi * i / sides)) * width / 2
                for i in range(sides)
            ]
        self.loft(mat, [[p + d for d in offsets] for p in (a, b)])

    def register(self, asset, name):
        for mat, (vertices, normals, faces) in self.surfaces.items():
            element(
                asset,
                "mesh",
                name=f"{name}_{mat}",
                inertia="convex",
                maxhullvert=32,
                vertex=values(np.ravel(vertices)),
                normal=values(np.ravel(normals)),
                face=values(np.ravel(faces)),
            )

    def place(self, world, name, pos=(0, 0, 0), paint=None):
        for mat in self.surfaces:
            material = paint if mat == "paint" else mat
            element(
                world,
                "geom",
                type="mesh",
                mesh=f"{name}_{mat}",
                pos=pos,
                material="line_" + material,
                contype=0,
                conaffinity=0,
                group=2,
            )


def brake(part, x, side, face):
    """Ventilated rotor, hub flange, caliper and five exposed wheel studs."""

    def disc(mat, radius, depth, offset=0):
        y = face + side * offset
        part.bar(mat, (x, y - side * depth, 0.35), (x, y, 0.35), radius * 2, sides=32)

    disc("graphite", 0.183, 0.056, -0.015)
    disc("rotor", 0.179, 0.015)
    disc("frame", 0.097, 0.012, 0.012)
    disc("alloy", 0.056, 0.018, 0.030)
    for i in range(5):
        angle = 2 * pi * i / 5
        a, z = x + 0.074 * cos(angle), 0.35 + 0.074 * sin(angle)
        part.bar(
            "alloy",
            (a, face + side * 0.009, z),
            (a, face + side * 0.035, z),
            0.020,
            sides=6,
        )
    for i in range(16):
        a = i * 2 * pi / 16
        b = a + 0.13
        part.bar(
            "graphite",
            (x + 0.129 * cos(a), face + side * 0.0015, 0.35 + 0.129 * sin(a)),
            (x + 0.164 * cos(b), face + side * 0.0015, 0.35 + 0.164 * sin(b)),
            0.006,
            0.004,
        )
    part.bar(
        "caliper",
        (x - 0.145, face - side * 0.020, 0.30),
        (x - 0.143, face - side * 0.020, 0.425),
        0.085,
        0.095,
        sides=8,
    )


def wheel(part, x, side):
    # Revolve an open profile around the axle. Its inner opening reveals the brake.
    n = 48

    def point(radius, angle, lateral):
        return (
            x + radius * cos(angle),
            side * (0.814 + lateral),
            0.35 + radius * sin(angle),
        )

    profile = [
        (-0.109, 0.222),
        (-0.115, 0.252),
        (-0.103, 0.308),
        (-0.082, 0.332),
        (-0.060, 0.340),
        (-0.039, 0.340),
        (-0.035, 0.331),
        (-0.029, 0.331),
        (-0.025, 0.340),
        (0.025, 0.340),
        (0.029, 0.331),
        (0.035, 0.331),
        (0.039, 0.340),
        (0.060, 0.340),
        (0.082, 0.332),
        (0.103, 0.308),
        (0.115, 0.252),
        (0.109, 0.222),
        (0.102, 0.213),
        (0.091, 0.205),
        (0.084, 0.207),
        (-0.094, 0.207),
        (-0.109, 0.222),
    ]
    for j, ((ya, ra), (yb, rb)) in enumerate(itertools.pairwise(profile)):
        material = "rubber" if j < 17 else "alloy" if j < 20 else "graphite"
        for i in range(n):
            a, b = 2 * pi * i / n, 2 * pi * (i + 1) / n
            quad = [
                point(ra, a, ya),
                point(ra, b, ya),
                point(rb, b, yb),
                point(rb, a, yb),
            ]
            part.face(material, quad if side < 0 else quad[::-1])
    for i in range(44):
        a = 2 * pi * i / 44
        for sign in (-1, 1):
            quad = [
                point(r, angle, sign * y)
                for r, angle, y in (
                    (0.341, a, 0.043),
                    (0.341, a + 0.020, 0.043),
                    (0.333, a + 0.078, 0.081),
                    (0.333, a + 0.050, 0.081),
                )
            ]
            part.face("tread", quad if sign * side < 0 else quad[::-1])
    front = side * 0.923
    for i in range(5):
        a = 2 * pi * i / 5
        for delta in (-0.21, 0.13):
            root = point(0.048, a, 0.118)
            mid = point(0.128, a + delta / 3, 0.095)
            end = point(0.212, a + delta, 0.104)
            part.bar("alloy", root, mid, 0.036, 0.024)
            part.bar("alloy", mid, end, 0.028, 0.018)
        lx, ly, lz = point(0.041, a + 0.64, 0.123)
        part.bar("graphite", (lx, ly, lz), (lx, ly + side * 0.006, lz), 0.014, sides=6)
    part.bar(
        "alloy", (x, front, 0.35), (x, front + side * 0.017, 0.35), 0.109, sides=24
    )
    part.bar(
        "frame",
        (x, front + side * 0.017, 0.35),
        (x, front + side * 0.020, 0.35),
        0.048,
        sides=20,
    )


# Station 04, forward axle, operator-facing side of the white body shell.
WHEEL_HUB = np.array([BAYS[3] + 1.36, LINE_Y - 0.814, 0.42 + 0.35])
WHEEL_START = np.array([-2.05, -0.91, 0.34])


def sample_wheel_xy(rng):
    """Sample clear floor on either side of the pickup benches, away from carts."""
    x_range = (-2.62, -0.98) if rng.random() < 0.55 else (0.97, 1.48)
    return np.array([rng.uniform(*x_range), rng.uniform(-1.95, -0.65)])


def add_service_wheel(root, physics_only):
    world = root.find("worldbody")
    body = element(world, "body", name="service_wheel", pos=WHEEL_START)
    element(body, "freejoint", name="service_wheel_joint")
    # Keep the physical wheel identical in the render and CUDA models.
    element(body, "inertial", pos=[0, 0, 0], mass=12, diaginertia=[0.38, 0.68, 0.38])
    element(
        body,
        "geom",
        name="tire_contact",
        type="cylinder",
        size=[0.34, 0.114],
        quat=[0.70710678, 0.70710678, 0, 0],
        group=3,
        friction=[1, 0.005, 0.001],
    )
    if not physics_only:
        tire = Part()
        wheel(tire, 0, -1)
        tire.register(root.find("asset"), "service")
        tire.place(body, "service", (0, 0.814, -0.35))
        camera(
            world, "wheel_staging", [-2.57, -1.92, 0.59], WHEEL_START + [0, 0, 0.07], 48
        )
        camera(world, "wheel_fit_view", [5.72, 0.77, 1.24], [4.52, 2.45, 0.94], 43)
    # A world-fixed hub locates the mount in both models. Site frames set the
    # wheel centre and axle; welding is enabled only after hand alignment.
    element(world, "site", name="front_hub", pos=WHEEL_HUB, size=0.012, group=5)
    element(body, "site", name="wheel_center", pos=[0, 0, 0], size=0.01, group=5)
    eq = root.find("equality")
    if eq is None:
        eq = element(root, "equality")
    element(
        eq,
        "weld",
        name="wheel_fastener",
        site1="front_hub",
        site2="wheel_center",
        active="false",
        solref=[0.012, 1],
    )


def suv_nose(y):
    """Plan-view bumper sweep shared by the fascia, lamps and grille."""
    return 2.37 - 0.065 * y**2 - 0.24 * abs(y) ** 6


def suv_fascia(p):
    def badge(x, z, radius):
        p.bar("graphite", (x - 0.017, 0, z), (x, 0, z), radius * 2, sides=32)
        ring = [
            (x + 0.006, radius * cos(a), z + radius * sin(a))
            for a in np.linspace(0, 2 * pi, 33)
        ]
        for a, b in itertools.pairwise(ring):
            p.bar("alloy", a, b, 0.008, sides=6)
        for strokes in [
            [(-0.49, 0.72), (0, 0.05), (0.49, 0.72)],
            [(-0.82, 0.29), (-0.44, -0.65), (0, -0.03), (0.44, -0.65), (0.82, 0.29)],
        ]:
            for (y1, z1), (y2, z2) in itertools.pairwise(strokes):
                p.bar(
                    "alloy",
                    (x + 0.008, y1 * radius, z + z1 * radius),
                    (x + 0.008, y2 * radius, z + z2 * radius),
                    0.012,
                    0.009,
                )

    def skin(mat, ys, lower, upper, inset):
        rows = [
            [(suv_nose(y) + inset, y, lower(y)), (suv_nose(y) + inset, y, upper(y))]
            for y in sorted(ys)
        ]
        p.smooth_strip(mat, rows[::-1])

    ys = np.linspace(-0.93, 0.93, 39)
    skin(
        "paint", ys, lambda y: 0.257 + 0.04 * y * y, lambda y: 0.995 + 0.020 * y * y, 0
    )
    # Continuous upper blackout panel with chrome blades meeting the lamps.
    skin(
        "rubber",
        ys,
        lambda y: 0.709 + 0.16 * y * y + max(0, (abs(y) - 0.86) * 1.05),
        lambda y: 0.988 + 0.020 * y * y - max(0, (abs(y) - 0.905) * 0.67),
        0.004,
    )
    for z in (0.775, 0.839, 0.904, 0.971):
        strip = np.linspace(-0.604, 0.604, 17)
        skin(
            "frame",
            strip,
            lambda y, z=z: z + 0.062 * y * y,
            lambda y, z=z: z + 0.027 + 0.062 * y * y,
            0.012,
        )
        if z in (0.839, 0.971):
            skin(
                "alloy",
                strip,
                lambda y, z=z: z + 0.018 + 0.062 * y * y,
                lambda y, z=z: z + 0.027 + 0.062 * y * y,
                0.015,
            )
    badge(2.397, 0.865, 0.083)
    # Deep lower grille and a metallic chin emphasize the width of the bumper.
    skin(
        "rubber",
        ys,
        lambda y: 0.33 + 0.037 * y * y,
        lambda y: 0.56 + 0.11 * y * y,
        0.009,
    )
    for z in (0.37, 0.424, 0.475, 0.526):
        skin(
            "frame",
            ys[4:-4],
            lambda y, z=z: z + 0.033 * y * y,
            lambda y, z=z: z + 0.012 + 0.033 * y * y,
            0.016,
        )
    skin(
        "alloy",
        ys,
        lambda y: 0.313 + 0.050 * y * y,
        lambda y: 0.335 + 0.050 * y * y,
        0.013,
    )
    for side in (-1, 1):

        def at(y, z, x=0.024, side=side):
            return (suv_nose(y) + x, side * y, z)

        lens_y = np.linspace(0.60, 0.926, 9)
        skin(
            "glint",
            side * lens_y,
            lambda y: 0.787 + 0.063 * y * y + max(0, (abs(y) - 0.865) * 1.10),
            lambda y: 0.972 + 0.013 * y * y - max(0, (abs(y) - 0.905) * 0.65),
            0.013,
        )
        for a, b in itertools.pairwise(
            [at(0.605, 0.956), at(0.71, 0.960), at(0.864, 0.966), at(0.918, 0.950)]
        ):
            p.bar("alloy", a, b, 0.012, 0.014)
        for y in (0.663, 0.777):
            x, sy, z = at(y, 0.89)
            p.bar("alloy", (x - 0.012, sy, z), (x + 0.001, sy, z), 0.086, sides=20)
            p.bar("glint", (x + 0.002, sy, z), (x + 0.006, sy, z), 0.063, sides=20)
            p.bar(
                "lens",
                (x + 0.006, sy, z + 0.005),
                (x + 0.008, sy, z + 0.005),
                0.034,
                sides=16,
            )
            p.bar(
                "alloy",
                (x + 0.010, sy - 0.022, z + 0.027),
                (x + 0.010, sy + 0.015, z + 0.032),
                0.007,
                sides=6,
            )
        for a, b in itertools.pairwise(
            [at(0.60, 0.850), at(0.68, 0.834), at(0.86, 0.854), at(0.911, 0.949)]
        ):
            p.bar("lens", a, b, 0.019, 0.016)
        p.bar("amber", at(0.905, 0.873), at(0.924, 0.932), 0.015, 0.015)
        # Recessed corner intake follows the bumper. The chrome surround has a
        # dark pocket behind it at every point, including its outboard return.
        vent = np.array(
            [
                (0.598, 0.348, 0.532),
                (0.658, 0.349, 0.570),
                (0.738, 0.356, 0.598),
                (0.819, 0.364, 0.615),
                (0.875, 0.379, 0.602),
                (0.902, 0.408, 0.583),
            ]
        )
        skin(
            "graphite",
            side * vent[:, 0],
            lambda y, limits=vent: np.interp(abs(y), limits[:, 0], limits[:, 1]),
            lambda y, limits=vent: np.interp(abs(y), limits[:, 0], limits[:, 2]),
            0.020,
        )
        for level in (0.421, 0.471, 0.521):
            skin(
                "frame",
                side * np.linspace(0.684, 0.876, 11),
                lambda y, h=level: h + 0.012 * abs(y),
                lambda y, h=level: h + 0.012 * abs(y) + 0.009,
                0.025,
            )
        for y in (0.36, 0.778):
            x, sy, z = at(y, 0.645, 0.009)
            p.bar("graphite", (x - 0.006, sy, z), (x + 0.003, sy, z), 0.027, sides=12)
            p.bar("paint", (x + 0.004, sy, z), (x + 0.006, sy, z), 0.019, sides=12)
        for a, b in itertools.pairwise(
            [
                at(0.634, 0.546),
                at(0.822, 0.614),
                at(0.90, 0.585),
                at(0.90, 0.406),
                at(0.80, 0.375),
            ]
        ):
            strip = np.linspace(abs(a[1]), abs(b[1]), 9)
            heights = np.linspace(a[2], b[2], len(strip))
            edges = [at(y, z, 0.029) for y, z in zip(strip, heights)]
            for begin, end in itertools.pairwise(edges):
                p.bar("alloy", begin, end, 0.020, 0.017)


def vehicle(trimmed):
    """Three-row SUV body and trim built in station coordinates around the trained service axle."""
    p = Part()
    stations = np.array(
        [
            (-2.39, 0.76, 1.00),
            (-2.31, 0.865, 1.074),
            (-2.08, 0.934, 1.095),
            (-1.68, 0.956, 1.10),
            (-0.83, 0.953, 1.093),
            (0.43, 0.950, 1.078),
            (1.14, 0.953, 1.061),
            (1.70, 0.942, 1.051),
            (2.06, 0.921, 1.029),
            (2.23, 0.850, 1.013),
            (2.33, 0.68, 1.001),
            (2.369, 0.04, 0.994),
        ]
    )

    def shape(x):
        return np.interp(x, stations[:, 0], stations[:, 1]), np.interp(
            x, stations[:, 0], stations[:, 2]
        )

    xs = set(stations[:, 0])
    for cx in (-1.36, 1.36):
        xs.update(cx + 0.404 * cos(a) for a in np.linspace(0, pi, 33))
    panels = []
    for x in sorted(value for value in xs if value <= 2.06):
        w, h = shape(x)
        dx = min(abs(x + 1.36), abs(x - 1.36))
        bottom = 0.267 if dx > 0.404 else 0.342 + sqrt(max(0, 0.404**2 - dx**2))
        panels.append(
            [
                (x, y, z)
                for y, z in [
                    (-w + 0.07, bottom),
                    (w - 0.07, bottom),
                    (w - 0.009, bottom + 0.032),
                    (w, bottom + 0.080),
                    (w - 0.018, bottom + 0.31 * (h - bottom)),
                    (w - 0.026, bottom + 0.55 * (h - bottom)),
                    (w - 0.012, h - 0.111),
                    (w - 0.018, h - 0.066),
                    (w - 0.043, h - 0.028),
                    (w - 0.075, h),
                    (-w + 0.075, h),
                    (-w + 0.043, h - 0.028),
                    (-w + 0.018, h - 0.066),
                    (-w + 0.012, h - 0.111),
                    (-w + 0.026, bottom + 0.55 * (h - bottom)),
                    (-w + 0.018, bottom + 0.31 * (h - bottom)),
                    (-w, bottom + 0.080),
                    (-w + 0.009, bottom + 0.032),
                ]
            ]
        )
    p.smooth_strip("paint", [r[1:10] for r in panels])
    p.smooth_strip("paint", [r[10:] + [r[0]] for r in panels])
    # Connect the fender returns to the actual edge of the grille. Extending the
    # closed hull behind the grille made its corners poke through the chrome.
    for side in (-1, 1):
        edge = (
            panels[-1][1:10] if side == 1 else [panels[-1][0], *panels[-1][10:][::-1]]
        )
        bottom, top = edge[0][2], edge[-1][2]
        rim = [
            (
                suv_nose(0.93),
                side * 0.93,
                0.292
                + (z - bottom) / (top - bottom) * (0.995 + 0.020 * 0.93**2 - 0.292),
            )
            for _, _, z in edge
        ]
        p.smooth_strip("paint", [rim, edge] if side < 0 else [edge, rim])
    p.face("paint", panels[0][::-1])
    for a, b in itertools.pairwise(panels):
        p.face("rubber", (a[0], a[1], b[1], b[0]))
    # Sculpt two continuous creases across the hood and roll the leading edge down to the lights.
    hood = []
    for t in np.linspace(0, 1, 25):
        row = []
        for f in np.linspace(1, -1, 35):
            # The leading edge follows the grille all the way around both front corners.
            y = f * (0.91 + 0.023 * sin(pi * t) + 0.020 * t)
            x = 0.90 + t * (suv_nose(y) - 0.90)
            _, h = shape(x)
            h = (1 - t) * h + t * (0.995 + 0.020 * y * y)
            crown = (
                0.030 * (1 - f * f) + 0.018 * np.exp(-(((abs(f) - 0.70) / 0.13) ** 2))
            ) * (1 - t * t)
            row.append((x, y, h + 0.008 + crown))
        hood.append(row)
    p.smooth_strip("paint", hood)
    p.smooth_strip(
        "paint", [hood[-1], [(x + 0.001, y, z - 0.012) for x, y, z in hood[-1]]]
    )
    for side in (-1, 1):
        p.bar(
            "frame",
            (-0.94, side * 0.922, 0.327),
            (0.94, side * 0.922, 0.327),
            0.095,
            0.109,
        )
        p.bar(
            "alloy",
            (-0.94, side * 0.954, 0.369),
            (0.93, side * 0.954, 0.369),
            0.015,
            0.022,
        )
        for cx in (-1.36, 1.36):
            # A wide black textured return sits around each stamped fender lip.
            arch = []
            for a in np.linspace(0, pi, 37):
                x = cx + 0.407 * cos(a)
                w, _ = shape(x)
                arch.append(
                    [
                        (cx + r * cos(a), side * (w + dy), 0.341 + r * sin(a))
                        for r, dy in [
                            (0.384, -0.030),
                            (0.390, 0.005),
                            (0.417, 0.012),
                            (0.445, 0.002),
                            (0.451, -0.009),
                        ]
                    ]
                )
            p.smooth_strip("rubber", arch if side == -1 else arch[::-1])
            for end in (-1, 1):
                x = cx + end * 0.411
                w, _ = shape(x)
                p.box("rubber", (x, side * w, 0.320), (0.064, 0.037, 0.091))
            if trimmed:
                brake(p, cx, side, side * 0.855)
                wheel(p, cx, side)
            else:
                brake(p, cx, side, side * 0.854)
                p.bar(
                    "frame",
                    (cx, side * 0.61, 0.35),
                    (cx, side * 0.83, 0.35),
                    0.13,
                    sides=16,
                )

        # Continuous black window surround, three door/quarter lights and the upright rear pillar.
        def glasspoint(x, z, out=0, side=side):
            width = np.interp(z, [1.055, 1.635], [0.902, 0.731])
            return (x, side * (width + out), z)

        outline = [
            (1.05, 1.09),
            (0.51, 1.595),
            (0.34, 1.630),
            (-1.68, 1.629),
            (-1.89, 1.57),
            (-2.09, 1.30),
            (-2.06, 1.174),
            (-1.83, 1.102),
            (-0.96, 1.079),
        ]
        pts = [glasspoint(x, z) for x, z in outline]
        if side > 0:
            pts.reverse()
        for a, b in itertools.pairwise([*pts, pts[0]]):
            p.bar("rubber", a, b, 0.033, 0.027)
        for bottom, top in [
            ((-0.332, 1.08), (-0.385, 1.628)),
            ((-1.458, 1.102), (-1.417, 1.625)),
        ]:
            p.bar("graphite", glasspoint(*bottom), glasspoint(*top), 0.076, 0.042)

        lights = [
            [
                (0.995, 1.105),
                (0.466, 1.583),
                (0.34, 1.604),
                (-0.32, 1.604),
                (-0.28, 1.103),
            ],
            [(-0.384, 1.104), (-0.43, 1.604), (-1.373, 1.604), (-1.416, 1.113)],
            [
                (-1.498, 1.12),
                (-1.462, 1.602),
                (-1.661, 1.597),
                (-1.832, 1.552),
                (-2.026, 1.297),
                (-1.998, 1.211),
                (-1.796, 1.143),
            ],
        ]
        for window in lights:
            pts = [glasspoint(x, z, 0.009) for x, z in window]
            if side > 0:
                pts.reverse()
            p.face("side_glazing", pts)
            for a, b in itertools.pairwise([*pts, pts[0]]):
                p.bar("rubber", a, b, 0.015, 0.013)
        for a, b in itertools.pairwise(outline + [outline[0]]):
            p.bar("alloy", glasspoint(*a, 0.016), glasspoint(*b, 0.016), 0.016, 0.016)
        for x in (-1.40, -0.31, 0.91):
            w, h = shape(x)
            points = [
                (x, side * (w - 0.025), h - 0.042),
                (x - 0.015, side * (w - 0.008), h - 0.107),
                (x - 0.012, side * (w - 0.021), 0.724),
                (x - 0.021, side * (w - 0.013), 0.497),
            ]
            if x > -0.9:
                points.append((x - 0.086, side * (w - 0.012), 0.393))
            for a, b in itertools.pairwise(points):
                p.bar("frame", a, b, 0.008, 0.008)
        # Door skins taper in at the waist, then catch a fine chrome strip above the sill.
        for a, b in itertools.pairwise(
            [
                (-1.74, 0.946, 0.91),
                (-1.11, 0.946, 0.938),
                (-0.32, 0.947, 0.939),
                (0.62, 0.946, 0.935),
                (0.98, 0.945, 0.922),
            ]
        ):
            p.bar(
                "paint",
                (a[0], side * a[1], a[2]),
                (b[0], side * b[1], b[2]),
                0.019,
                0.024,
            )
        vent = [
            (0.51, 0.967, 0.981),
            (0.89, 0.962, 0.991),
            (0.835, 0.964, 0.951),
            (0.57, 0.967, 0.948),
        ]
        p.face("graphite", [(x, side * y, z) for x, y, z in vent])
        p.face("graphite", [(x, side * y, z) for x, y, z in reversed(vent)])
        p.bar(
            "alloy",
            (0.51, side * 0.971, 0.980),
            (0.88, side * 0.967, 0.991),
            0.009,
            0.010,
        )
        for x in (-1.29, -0.19):
            w, _ = shape(x)
            p.bar(
                "graphite",
                (x - 0.072, side * (w - 0.004), 1.006),
                (x + 0.069, side * (w - 0.005), 1.006),
                0.028,
                0.026,
            )
            p.bar(
                "alloy",
                (x - 0.069, side * (w + 0.010), 1.012),
                (x + 0.060, side * (w + 0.011), 1.012),
                0.021,
                0.020,
            )
        for a, b in itertools.pairwise(
            [
                (-1.97, 1.622),
                (-1.80, 1.712),
                (-1.43, 1.759),
                (-0.34, 1.769),
                (0.34, 1.724),
                (0.41, 1.679),
            ]
        ):
            p.bar(
                "graphite",
                (a[0], side * 0.607, a[1]),
                (b[0], side * 0.607, b[1]),
                0.038,
                0.037,
                sides=8,
            )
        p.bar(
            "rubber",
            (0.796, side * 0.856, 1.142),
            (0.706, side * 0.988, 1.185),
            0.05,
            sides=8,
        )
        mirror = []
        for x, y, w, z in [
            (0.605, 0.994, 0.065, 1.202),
            (0.645, 1.01, 0.094, 1.21),
            (0.749, 1.023, 0.085, 1.215),
            (0.793, 1.009, 0.033, 1.219),
        ]:
            mirror.append(
                [
                    (x, side * (y + w * cos(a)), z + 0.053 * sin(a))
                    for a in np.linspace(0, 2 * pi, 13)[:-1]
                ]
            )
        p.loft("graphite", mirror if side > 0 else mirror[::-1])
        p.bar(
            "lens",
            (0.645, side * 1.104, 1.209),
            (0.747, side * 1.108, 1.208),
            0.012,
            0.013,
        )
        p.bar(
            "red",
            (-2.378, side * 0.373, 0.987),
            (-2.323, side * 0.826, 1.007),
            0.061,
            0.088,
        )
        p.bar(
            "red",
            (-2.323, side * 0.826, 1.007),
            (-2.094, side * 0.932, 1.029),
            0.053,
            0.066,
        )
    # Glazing and painted stampings share boundary vertices at both roof headers.
    profiles = np.array([
        (-2.077, 0.667, 1.583), (-1.97, 0.706, 1.640), (-1.75, 0.739, 1.665),
        (-1.36, 0.750, 1.675), (-0.60, 0.752, 1.681), (-0.04, 0.744, 1.674),
        (0.29, 0.726, 1.654), (0.506, 0.704, 1.615),
    ])
    across = np.linspace(-1, 1, 25)

    def roof_at(x, f):
        px, pw, pz = profiles.T
        bow = np.interp(x, px, [-.046, -.020, 0, 0, 0, 0, .016, .043])
        crown = np.interp(x, px, [.025, .038, .042, .042, .042, .042, .038, .025])
        return (x + bow * (1-f*f), f * np.interp(x, px, pw), np.interp(x, px, pz) + crown*(1-f*f))

    def pane(front, t, f):
        lower = np.array((1.109,.874,1.071) if front else (-2.332,.819,1.09))
        upper = profiles[-1 if front else 0]
        x,w,z = lower*(1-t) + upper*t
        return (x+(.043 if front else -.046)*(1-f*f), w*f,z+.025*(1-f*f))

    def trim_rows(mat, rows, outward):
        rows = np.asarray(rows)
        normal = np.cross(rows[0,1]-rows[0,0], rows[-1,0]-rows[0,0])
        p.smooth_strip(mat, rows if normal @ outward >= 0 else rows[:,::-1])

    for front in (True, False):
        rows = [[pane(front,t,f) for f in across] for t in np.linspace(0,1,15)]
        trim_rows("glazing",rows,(1 if front else -1,0,1))
        for row in (rows[0],rows[-1]):
            for a,b in itertools.pairwise(row):
                p.bar("rubber",a,b,.012,sides=6)
    xs = np.unique(np.r_[profiles[:,0],-1.89,-1.68,.34])
    p.smooth_strip("paint",[[roof_at(x,f) for f in across[::-1]] for x in xs])
    for side in (-1,1):
        for front in (True,False):
            # The A- and D-pillars fill the complete gap from the side light
            # to the curved windscreen/backlight, including the upper corners.
            outline = ([(1.05,1.09),(.51,1.595)] if front else
                       [(-1.83,1.102),(-2.06,1.174),(-2.09,1.30),(-1.89,1.57)])
            lo,hi = outline[0][1],outline[-1][1]
            rows=[]
            for x,z in outline:
                edge = np.array(pane(front,(z-lo)/(hi-lo),side))
                rail = np.array(glasspoint(x,z,-.002,side))
                mid=(edge+rail)*.5
                mid[1]+=side*(.004 if front else .018)
                rows.append([edge,mid,rail])
            trim_rows("paint",rows,(0,side,0))
            # Finish the D-pillar at the gutter instead of leaving open space behind the chrome.
            end=roof_at(outline[-1][0],side)
            corner=[*rows[-1],end]
            if np.linalg.norm(np.array(end)-rows[-1][0])>.005:
                if side<0: corner=corner[::-1]
                p.face("paint",corner)
        top=[(-1.89,1.57),(-1.68,1.629),(.34,1.630),(.51,1.595)]
        edge_x=np.unique(np.r_[[v[0] for v in top],xs[(xs>-1.89)&(xs<.506)]])
        rows=[[glasspoint(x,np.interp(x,*np.array(top).T),-.002,side),
               roof_at(min(x,.506),side)] for x in edge_x]
        trim_rows("paint",rows,(0,side,0))
        for a,b in itertools.pairwise(xs):
            p.bar("rubber",roof_at(a,side*.985),roof_at(b,side*.985),.010,sides=6)
    panel=[]
    for t in np.linspace(0,1,29):
        x=-1.52+1.66*t
        width=.70+.047*min(1,t*12,(1-t)*12)
        panel.append([(a,b,c+.004) for a,b,c in
                      (roof_at(x,f) for f in np.linspace(width,-width,23))])
    p.smooth_strip("panoramic",panel)
    # Interior parts remain visible through the laminated windshield.
    p.box("graphite", (-0.56, 0, 0.605), (3.1, 1.65, 0.08))
    p.box("graphite", (0.73, 0, 1.022), (0.32, 1.59, 0.135))
    p.box("frame", (0.66, 0, 1.105), (0.22, 0.37, 0.025))
    p.box("seat", (-1.62, 0, 0.87), (0.46, 1.18, 0.15))
    p.bar("seat", (-1.78, -0.59, 1.012), (-1.78, 0.59, 1.012), 0.27, 0.14)
    for side in (-1, 1):
        p.box("seat", (-1.78, side * 0.37, 1.194), (0.125, 0.211, 0.157))
    steering = []
    for a in np.linspace(0, 2 * pi, 29):
        steering.append(
            (0.526 - 0.054 * sin(a), 0.404 + 0.168 * cos(a), 1.113 + 0.143 * sin(a))
        )
    for a, b in itertools.pairwise(steering):
        p.bar("rubber", a, b, 0.027, sides=8)
    for i in (0, 14, 21):
        p.bar("graphite", (0.524, 0.404, 1.113), steering[i], 0.031, 0.017)
    p.box("graphite", (0.526, 0.404, 1.113), (0.055, 0.105, 0.065))
    p.bar("rubber", (0.509, 0, 1.586), (0.575, 0, 1.488), 0.018, sides=8)
    p.box("graphite", (0.577, 0, 1.488), (0.047, 0.23, 0.076))
    for y in (-0.38, 0.35):
        p.bar(
            "rubber", (1.104, y - 0.27, 1.115), (1.046, y + 0.223, 1.167), 0.018, 0.021
        )
    p.box("graphite", (0.83, 0, 1.041), (0.34, 1.50, 0.11))
    for side in (-1, 1):
        for x in (-0.93, 0.07):
            cy = side * 0.406
            for z, cx, width, thick in [
                (0.825, x, 0.199, 0.204),
                (0.914, x - 0.134, 0.202, 0.091),
                (1.11, x - 0.215, 0.204, 0.070),
                (1.205, x - 0.26, 0.151, 0.050),
            ]:
                ring = [
                    (cx + thick * cos(a), cy + width * sin(a), z)
                    for a in np.linspace(0, 2 * pi, 17)[:-1]
                ]
                if z == 0.825:
                    profile = [ring]
                else:
                    profile.append(ring)
            p.loft("seat", profile)
            for y in (-0.060, 0.060):
                p.bar(
                    "alloy",
                    (x - 0.25, cy + y, 1.19),
                    (x - 0.265, cy + y, 1.263),
                    0.012,
                    sides=8,
                )
            headrest = []
            for z, w, d in [
                (1.246, 0.092, 0.045),
                (1.27, 0.117, 0.059),
                (1.355, 0.118, 0.061),
                (1.376, 0.093, 0.044),
            ]:
                headrest.append(
                    [
                        (x - 0.267 + d * cos(a), cy + w * sin(a), z)
                        for a in np.linspace(0, 2 * pi, 17)[:-1]
                    ]
                )
            p.loft("seat", headrest)
    # Pressed liftgate below the backlight, continuous taillamp bar and two-piece spoiler.
    for z, mat, thickness in [
        (0.992, "rubber", 0.069),
        (1.008, "red", 0.023),
        (0.963, "alloy", 0.012),
    ]:
        ys = np.linspace(-0.81, 0.81, 19)
        for y0, y1 in itertools.pairwise(ys):
            p.bar(
                mat,
                (-2.405 + 0.060 * y0 * y0, y0, z + 0.024 * y0 * y0),
                (-2.405 + 0.060 * y1 * y1, y1, z + 0.024 * y1 * y1),
                0.020,
                thickness,
            )
    for side in (-1, 1):
        for a, b in itertools.pairwise(
            [
                (-2.396, side * 0.67, 0.98),
                (-2.396, side * 0.696, 0.76),
                (-2.388, side * 0.617, 0.572),
            ]
        ):
            p.bar("graphite", a, b, 0.010, 0.009)
    # Molded rear spoiler attaches along its entire leading edge.
    spoiler=[]
    for f in across[::-1]:
        lead=np.asarray(roof_at(-1.99,f))
        lip=np.asarray(roof_at(-2.077,f))+[-.072,0,.012]
        spoiler.append([lead,lip,lip-[0,0,.021],lead-[0,0,.018]])
    p.loft("paint",spoiler)
    p.bar("red", (-2.18,-.23,1.611),(-2.18,.23,1.611),.012,.013)
    p.box("rubber", (-2.366, 0, 0.378), (0.077, 1.63, 0.151))
    p.box("alloy", (-2.401, 0, 0.322), (0.026, 1.55, 0.026))
    p.box("graphite", (-2.395, 0, 0.764), (0.018, 0.445, 0.130))
    suv_fascia(p)
    return p


def portal():
    p = Part()
    for side in (-1, 1):
        y = side * 2.08
        p.box("frame", (0, y, 0.10), (0.36, 0.34, 0.20))
        p.box("porcelain", (0, y, 1.34), (0.17, 0.18, 2.50))
        p.box("aluminum", (0, y - side * 0.096, 1.56), (0.082, 0.017, 1.90))
        p.bar("porcelain", (0, y, 2.56), (0, side * 1.30, 3.55), 0.18, 0.18)
        p.bar(
            "lamp",
            (0.104, y - side * 0.091, 2.52),
            (0.104, side * 1.28, 3.52),
            0.066,
            0.047,
        )
        p.box("amber", (0, y, 0.43), (0.179, 0.19, 0.28))
    p.box("porcelain", (0, 0, 3.56), (0.18, 2.70, 0.17))
    p.box("lamp", (0.014, 0, 3.457), (0.088, 2.48, 0.038))
    return p


def track_bay():
    p = Part()
    p.box("lane", (0, 0, 0.008), (5.99, 2.68, 0.016))
    for side in (-1, 1):
        p.box("aluminum", (0, side * 0.63, 0.04), (5.98, 0.11, 0.08))
        p.box("amber", (0, side * 1.37, 0.009), (5.98, 0.048, 0.017))
        p.box("graphite", (0, side * 1.29, 0.020), (5.98, 0.065, 0.040))
        p.box("frame", (0, side * 0.55, 0.16), (2.73, 0.13, 0.18))
    for x in np.linspace(-2.78, 2.78, 15):
        for side in (-1, 1):
            p.box("joint", (x, side * 1.13, 0.020), (0.022, 0.24, 0.014))
    for x in (-1.18, 1.18):
        for side in (-1, 1):
            p.bar(
                "graphite",
                (x, side * 0.55, 0.125),
                (x, side * 0.72, 0.125),
                0.20,
                sides=16,
            )
            p.bar(
                "rotor",
                (x, side * 0.72, 0.125),
                (x, side * 0.73, 0.125),
                0.099,
                sides=12,
            )
    p.box("graphite", (0, 0, 0.25), (2.83, 1.30, 0.10))
    for x in (-0.94, 0.94):
        p.box("amber", (x, 0, 0.35), (0.19, 1.43, 0.14))
        for y in (-0.66, 0.66):
            p.box("frame", (x, y, 0.51), (0.15, 0.16, 0.18))
            p.box("rubber", (x, y, 0.611), (0.19, 0.18, 0.036))
    return p


def cabinet():
    p = Part()
    for y in (-0.29, 0.29):
        for x in (-0.53, 0.53):
            p.bar("rubber", (x, y - 0.025, 0.1), (x, y + 0.025, 0.1), 0.16, sides=12)
            p.box("aluminum", (x, y, 0.64), (0.036, 0.036, 1.02))
    for z in (0.24, 0.65, 1.12):
        p.box("aluminum", (0, 0, z), (1.18, 0.70, 0.056))
    for z in (0.29, 0.70):
        for x in (-0.305, 0.305):
            p.box("bins", (x, 0, z + 0.079), (0.54, 0.56, 0.158))
            for y in (-0.27, 0.27):
                p.box("bins", (x, y, z + 0.17), (0.57, 0.034, 0.054))
            p.box("paper", (x, -0.286, z + 0.081), (0.19, 0.012, 0.057))
            p.box("graphite", (x, -0.288, z + 0.143), (0.116, 0.014, 0.028))
            for dx in (-0.22, -0.16, 0.16, 0.22):
                p.box("bins", (x + dx, -0.285, z + 0.072), (0.015, 0.018, 0.14))
            for dx in (-0.063, -0.051, -0.032, -0.012, 0.017, 0.036, 0.062):
                p.box("frame", (x + dx, -0.294, z + 0.083), (0.006, 0.004, 0.031))
    # Shallow foam nest with sockets and a cordless torque wrench on the cart top.
    p.box("rubber", (-0.20, -0.09, 1.159), (0.56, 0.34, 0.020))
    for i in range(6):
        x = -0.414 + i * 0.070
        radius = 0.014 + i * 0.0015
        p.bar("alloy", (x, -0.180, 1.169), (x, -0.180, 1.202), radius * 2, sides=12)
        p.bar(
            "graphite", (x, -0.180, 1.202), (x, -0.180, 1.203), radius * 1.35, sides=6
        )
    p.bar("graphite", (-0.37, -0.053, 1.190), (-0.15, -0.053, 1.190), 0.042, sides=10)
    p.bar("alloy", (-0.15, -0.053, 1.190), (-0.023, -0.053, 1.190), 0.025, sides=10)
    for y in (-0.055, 0.055):
        p.bar("frame", (0.55, y, 1.075), (0.64, y, 1.14), 0.025, sides=8)
    p.bar("graphite", (0.64, -0.055, 1.14), (0.64, 0.055, 1.14), 0.030, sides=8)
    p.box("frame", (0, 0.14, 1.32), (0.066, 0.065, 0.36))
    p.box("graphite", (0, 0.13, 1.51), (0.50, 0.07, 0.30))
    for z in (1.45, 1.50, 1.55):
        p.box("mint", (-0.058, 0.09, z), (0.20, 0.012, 0.014))
    p.box("cyan", (0.115, 0.09, 1.51), (0.086, 0.012, 0.112))
    return p


def parts_rack():
    """Line-side supermarket with gravity-feed totes and replenishment labels."""
    p = Part()
    for x in (-1.52, 0, 1.52):
        for y in (-0.47, 0.47):
            p.box("frame", (x, y, 0.93), (0.065, 0.065, 1.86))
            p.box("amber", (x, y, 0.13), (0.092, 0.092, 0.26))
        p.bar("aluminum", (x, -0.46, 0.30), (x, 0.46, 1.75), 0.035)
    for z in (0.24, 0.88, 1.51):
        p.box("aluminum", (0, 0, z), (3.10, 1.0, 0.07))
        p.box("amber", (0, 0.50, z), (3.12, 0.037, 0.08))
        for i in range(5):
            x = -1.24 + i * 0.62
            p.box("bins", (x, 0, z + 0.086), (0.54, 0.70, 0.11))
            for side in (-1, 1):
                p.box("bins", (x + side * 0.255, 0, z + 0.20), (0.034, 0.70, 0.23))
                p.box("bins", (x, side * 0.335, z + 0.175), (0.52, 0.037, 0.18))
            p.box("paper", (x, 0.359, z + 0.19), (0.17, 0.010, 0.057))
    return p


def line_controls():
    p = Part()
    p.box("frame", (0, 0, 0.09), (0.70, 0.47, 0.18))
    p.box("porcelain", (0, 0, 0.97), (0.72, 0.49, 1.59))
    p.box("aluminum", (0, -0.254, 1.0), (0.635, 0.024, 1.38))
    p.box("graphite", (0, -0.277, 1.35), (0.43, 0.025, 0.26))
    p.box("glass", (0, -0.296, 1.35), (0.38, 0.016, 0.205))
    for k in range(3):
        p.box(
            "mint", (-0.047, -0.306, 1.30 + 0.047 * k), (0.18 - 0.035 * k, 0.008, 0.015)
        )
    for x, mat in ((-0.17, "red"), (0, "mint"), (0.17, "amber")):
        p.bar(mat, (x, -0.265, 0.99), (x, -0.296, 0.99), 0.048, sides=10)
    p.bar("frame", (0.20, 0, 1.75), (0.20, 0, 1.99), 0.034, sides=8)
    for i, mat in enumerate(("red", "amber", "mint")):
        p.bar(
            mat,
            (0.20, 0, 1.98 + i * 0.06),
            (0.20, 0, 2.032 + i * 0.06),
            0.068,
            sides=12,
        )
    return p


def service_drop():
    p = Part()
    p.box("frame", (0, 0, 3.67), (0.52, 0.25, 0.19))
    p.bar("amber", (0, -0.115, 3.45), (0, 0.115, 3.45), 0.37, sides=16)
    p.bar("graphite", (0, -0.123, 3.45), (0, -0.118, 3.45), 0.23, sides=16)
    points = [
        (0.064 * cos(i * pi / 6), 0.064 * sin(i * pi / 6), 3.29 - i * 0.013)
        for i in range(85)
    ]
    for a, b in itertools.pairwise(points):
        p.bar("cyan", a, b, 0.019, sides=6)
    p.bar("graphite", points[-1], (0.04, 0, 1.89), 0.024, sides=6)
    # Pneumatic nutrunner with pistol grip, battery-sized counterweight and hex socket.
    p.bar("graphite", (0.04, 0, 1.895), (0.01, 0, 1.77), 0.047, sides=10)
    p.bar("amber", (-0.072, 0, 1.76), (0.092, 0, 1.76), 0.073, sides=12)
    p.bar("frame", (0.091, 0, 1.76), (0.133, 0, 1.76), 0.056, sides=12)
    p.bar("alloy", (0.133, 0, 1.76), (0.192, 0, 1.76), 0.026, sides=8)
    p.bar("graphite", (0.192, 0, 1.76), (0.227, 0, 1.76), 0.038, sides=6)
    for side in (-1, 1):
        p.bar(
            "alloy", (0, side * 0.123, 3.45), (0, side * 0.130, 3.45), 0.083, sides=12
        )
        for k in range(5):
            a = 2 * pi * k / 5
            x, z = 0.141 * cos(a), 3.45 + 0.141 * sin(a)
            p.bar(
                "graphite", (x, side * 0.116, z), (x, side * 0.122, z), 0.023, sides=6
            )
    return p


def wheel_assist():
    """Balanced line-side lifting arm with a three-pad wheel gripper."""
    p = Part()
    axle = [(0, 0, 0.70), (0.28, 0.08, 1.64), (0.82, 0.31, 1.32), (0.98, 0.33, 1.25)]
    p.box("frame", (0, 0, 0.052), (0.52, 0.47, 0.10))
    for x in (-0.20, 0.20):
        for y in (-0.17, 0.17):
            p.bar("alloy", (x, y, 0.10), (x, y, 0.12), 0.042, sides=6)
    p.bar("frame", (0, 0, 0.10), (0, 0, 0.58), 0.26, sides=20)
    p.bar("amber", (0, 0, 0.55), axle[0], 0.31, sides=20)
    for a, b, width in zip(axle, axle[1:], (0.13, 0.10, 0.062)):
        for dy in (-0.08, 0.08):
            p.bar(
                "amber", (a[0], a[1] + dy, a[2]), (b[0], b[1] + dy, b[2]), width, 0.066
            )
    for x, y, z in axle[:3]:
        p.bar("rubber", (x, y - 0.125, z), (x, y + 0.125, z), 0.18, sides=20)
        p.bar("rotor", (x, y - 0.134, z), (x, y - 0.124, z), 0.117, sides=16)
    p.bar("graphite", (0.06, 0.12, 0.65), (0.29, 0.15, 1.25), 0.072, sides=12)
    p.bar("alloy", (0.29, 0.15, 1.25), (0.40, 0.16, 1.55), 0.038, sides=12)
    for a, b in itertools.pairwise(
        [
            (0, 0.13, 0.46),
            (-0.15, 0.13, 0.75),
            (0.13, 0.20, 1.68),
            (0.32, 0.24, 1.73),
            (0.66, 0.39, 1.35),
            (0.94, 0.42, 1.30),
        ]
    ):
        p.bar("graphite", a, b, 0.030, sides=8)
    for angle in (pi / 2, 7 * pi / 6, 11 * pi / 6):
        x, z = 0.99 + 0.24 * cos(angle), 1.24 + 0.24 * sin(angle)
        p.bar("frame", (0.99, 0.35, 1.24), (x, 0.35, z), 0.049, 0.037)
        p.bar("rubber", (x, 0.345, z), (x, 0.426, z), 0.075, sides=12)
    return p


def bench_trim(z, width):
    """Anodized rails, gussets and adjustable feet surrounding the workbench colliders."""
    p = Part()
    for lx in (-0.11, 0.11):
        for ly in (-width * 0.8, width * 0.8):
            p.bar("frame", (lx, ly, 0.003), (lx, ly, 0.019), 0.052, sides=12)
            p.bar("alloy", (lx, ly, 0.019), (lx, ly, 0.060), 0.027, sides=6)
            p.box(
                "graphite",
                (lx + np.sign(lx) * 0.016, ly, z * 0.50),
                (0.0025, 0.006, z * 0.83),
            )
        p.box("aluminum", (lx, 0, z - 0.075), (0.030, width * 1.80, 0.045))
    for side in (-1, 1):
        p.box("aluminum", (0, side * width * 0.8, z - 0.075), (0.246, 0.028, 0.045))
        for lx in (-0.087, 0.087):
            ly = side * width * 0.8
            p.bar(
                "frame",
                (lx, ly, z - 0.065),
                (np.sign(lx) * 0.11, ly, z - 0.126),
                0.012,
                0.014,
            )
    return p


def building():
    p = Part()
    for y in (-9, 9):
        p.box("porcelain", (0, y, 1.55), (40, 0.15, 3.10))
        p.box("daylight", (0, y, 4.55), (40, 0.13, 3.0))
        inner = y - np.sign(y) * 0.091
        p.box("frame", (0, inner, 0.20), (39.8, 0.028, 0.39))
        for x in range(-19, 20):
            p.box("aluminum", (x, inner, 1.67), (0.018, 0.032, 2.52))
        for z in (2.51, 2.62):
            p.bar(
                "aluminum",
                (-19.7, inner - np.sign(y) * 0.06, z),
                (19.7, inner - np.sign(y) * 0.06, z),
                0.041,
                sides=8,
            )
        for z in (3.08, 4.52, 6.03):
            p.box("aluminum", (0, y - np.sign(y) * 0.075, z), (40, 0.075, 0.09))
        for x in range(-20, 21, 2):
            p.box("aluminum", (x, y, 4.54), (0.083, 0.18, 3.0))
    for x in (-20, 20):
        p.box("porcelain", (x, 0, 3.05), (0.15, 18, 6.1))
        p.box("frame", (x - np.sign(x) * 0.09, -2, 1.92), (0.12, 3.72, 3.84))
        for z in np.arange(0.15, 3.8, 0.22):
            p.box("aluminum", (x - np.sign(x) * 0.16, -2, z), (0.035, 3.48, 0.16))
    p.box("porcelain", (0, 0, 6.48), (40, 18, 0.14))
    for x in range(-18, 19, 6):
        for y in (-8.4, 8.4):
            p.box("frame", (x, y, 3.08), (0.20, 0.22, 6.16))
            p.box("amber", (x, y, 0.57), (0.22, 0.24, 1.14))
        for h in (5.62, 6.25):
            p.box("aluminum", (x, 0, h), (0.12, 17.1, 0.12))
        for i in range(12):
            y = -8.4 + i * 1.4
            z1, z2 = (5.63, 6.24) if i % 2 == 0 else (6.24, 5.63)
            p.bar("aluminum", (x, y, z1), (x, y + 1.4, z2), 0.069)
    for y in (-6.5, -2.4, 2.25, 6.4):
        p.box("frame", (0, y, 5.40), (39.7, 0.14, 0.14))
        for x in BAYS:
            p.box("lamp", (x, y, 5.30), (4.86, 0.13, 0.045))
    # Utility duct and suspended runway hangers share the roof truss pitch.
    for y in (-5.85, 7.05):
        p.bar("aluminum", (-19.7, y, 4.90), (19.7, y, 4.90), 0.43, sides=12)
        for x in BAYS:
            p.bar("frame", (x - 0.035, y, 4.90), (x + 0.035, y, 4.90), 0.454, sides=12)
            p.bar("frame", (x, y, 5.08), (x, y, 5.68), 0.043)
    for x in BAYS:
        for y in (LINE_Y - 1.65, LINE_Y + 1.65):
            p.bar("frame", (x, y, 3.90), (x, y, 5.66), 0.047)
    for y in (LINE_Y - 1.65, LINE_Y + 1.65):
        p.box("aluminum", (0, y, 3.85), (38, 0.18, 0.13))
    p.box("cyan", (0, LINE_Y + 1.80, 3.99), (38, 0.047, 0.047))
    for x in range(-18, 19, 3):
        p.box("joint", (x, 0, 0.002), (0.012, 17.9, 0.004))
    for y in (-4.65, -2.6):
        p.box("paper", (0, y, 0.005), (38, 0.061, 0.010))
    # Warm anti-fatigue service decking parallels the central conveyor.
    for y in (LINE_Y - 2.20, LINE_Y + 2.20):
        segments = ((-19, -1.45), (1.65, 19)) if y < LINE_Y else ((-19, 19),)
        for start, end in segments:
            center = (start + end) / 2
            p.box("deck", (center, y, 0.009), (end - start, 1.51, 0.018))
            p.box(
                "amber",
                (center, y + np.sign(y - LINE_Y) * 0.74, 0.022),
                (end - start, 0.055, 0.012),
            )
        for x in range(-18, 20, 2):
            if x == 0 and y < LINE_Y:
                continue
            p.box("joint", (x, y, 0.021), (0.013, 1.46, 0.008))
    for x in BAYS:
        p.box("paper", (x, -3.62, 0.007), (0.61, 0.084, 0.013))
        for sign in (-1, 1):
            p.bar(
                "paper",
                (x + 0.28, -3.62, 0.013),
                (x + 0.052, -3.62 + sign * 0.16, 0.013),
                0.061,
                0.012,
            )
    return p


def camera(world, name, eye, target, fovy):
    forward = np.subtract(target, eye, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    element(
        world,
        "camera",
        name=name,
        pos=eye,
        xyaxes=[*right, *np.cross(right, forward)],
        fovy=fovy,
    )


def signage(asset, world, number, x):
    # Independent plates keep the numbered station graphics readable from the aisle.
    mat = f"bay_sign_{number}"
    file = Path(__file__).with_name("signs") / f"{number:02d}.png"
    element(asset, "texture", name=mat, type="2d", file=str(file.resolve()))
    element(
        asset,
        "material",
        name=mat,
        texture=mat,
        texuniform="false",
        emission=0.17,
        specular=0.1,
    )
    element(
        world,
        "geom",
        type="box",
        pos=[x, LINE_Y - 2.24, 2.64],
        size=[0.50, 0.048, 0.219],
        material=mat,
        contype=0,
        conaffinity=0,
        group=2,
    )


def add_assembly_line(root):
    asset, world = root.find("asset"), root.find("worldbody")
    floor_texture = Path(__file__).with_name("concrete.png")
    element(
        asset,
        "texture",
        name="line_concrete",
        type="2d",
        file=str(floor_texture.resolve()),
    )
    element(
        asset,
        "material",
        name="line_floor",
        texture="line_concrete",
        texrepeat=[0.62, 0.62],
        texuniform="true",
        specular=0.055,
        shininess=0.12,
    )
    for mat, rgb in COLORS.items():
        glossy = mat in (
            "ice",
            "petrol",
            "silverblue",
            "window_light",
            "inspection_glint",
            "pine",
            "champagne",
            "copper",
            "slate",
            "glass",
            "glazing",
            "side_glazing",
            "panoramic",
            "alloy",
            "rotor",
        )
        emission = {"lamp": 0.65, "daylight": 0.34, "lens": 0.19, "mint": 0.27}.get(
            mat, 0
        )
        element(
            asset,
            "material",
            name="line_" + mat,
            rgba=[*rgb, {"glazing": 0.31, "side_glazing": 0.49}.get(mat, 1)],
            specular=0.73 if glossy else 0.12,
            shininess=0.55 if glossy else 0.16,
            emission=emission,
        )
    visual = element(root, "visual")
    element(
        visual,
        "headlight",
        ambient=[0.32, 0.32, 0.32],
        diffuse=[0.34, 0.34, 0.34],
        specular=[0.11] * 3,
    )
    element(
        visual, "map", znear=0.006, zfar=18, fogstart=12, fogend=18, shadowscale=4.8
    )
    element(visual, "global", offwidth=1280, offheight=720)
    element(root, "statistic", center=[0, 0, 1], extent=4)
    # Local shadow map follows the workcell; broad directional lights illuminate
    # the surrounding bays without self-shadowing the roof and the inspection lamps.
    element(
        world,
        "light",
        pos=[1.0, -1.3, 4],
        dir=[-0.23, 0.30, -1],
        cutoff=62,
        diffuse=[0.33, 0.33, 0.31],
        specular=[0.01] * 3,
        castshadow="true",
    )
    for direction, diffuse in [
        ((0.48, 0.36, -1), (0.58, 0.55, 0.49)),
        ((-0.33, -0.60, -1), (0.31, 0.34, 0.38)),
    ]:
        element(
            world,
            "light",
            directional="true",
            pos=[0, 0, 5],
            dir=direction,
            diffuse=diffuse,
            specular=[0.12] * 3,
            castshadow="false",
        )
    parts = {
        "hall": building(),
        "assist": wheel_assist(),
        "portal": portal(),
        "carrier": track_bay(),
        "cart": cabinet(),
        "rack": parts_rack(),
        "controls": line_controls(),
        "reel": service_drop(),
        "finished": vehicle(True),
        "shell": vehicle(False),
    }
    for name, p in parts.items():
        p.register(asset, name)
    parts["hall"].place(world, "hall")
    for index, (x, paint) in enumerate(
        zip(BAYS, ("pine", "champagne", "silverblue", "ice", "pine", "slate"))
    ):
        parts["carrier"].place(world, "carrier", (x, LINE_Y, 0))
        name = "shell" if index in (0, 3, 4) else "finished"
        parts[name].place(world, name, (x, LINE_Y, 0.42), paint)
        for offset in (-1.6, 1.6):
            parts["portal"].place(world, "portal", (x + offset, LINE_Y, 0))
        parts["reel"].place(world, "reel", (x + 0.85, LINE_Y - 1.65, 0))
        for cart_y in (-1.28, 6.15):
            parts["cart"].place(world, "cart", (x - 0.55, cart_y, 0))
        if index in (0, 1, 4, 5):
            parts["assist"].place(world, "assist", (x - 0.46, LINE_Y - 1.54, 0.021))
        parts["rack"].place(world, "rack", (x, -6.50, 0))
        parts["controls"].place(world, "controls", (x - 1.6, LINE_Y + 2.65, 0))
        signage(asset, world, index + 1, x + 1.6)
    camera(world, "station_view", (2.38, -2.12, 1.73), (0, 0.38, 0.99), 45)
    camera(world, "line_overview", (12.4, -5.30, 3.83), (-3, 2.05, 1.25), 58)
    camera(world, "trim_inspection", (1.24, 5.08, 1.72), (-3.02, 3.2, 1.25), 51)
    camera(world, "inspection_aisle", (17.5, 0.20, 1.65), (-7, 2.6, 1.43), 54)
