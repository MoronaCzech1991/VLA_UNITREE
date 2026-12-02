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
    "seat": (0.18, 0.21, 0.22),
    "glass": (0.15, 0.235, 0.26),
    "glint": (0.28, 0.385, 0.40),
    "daylight": (0.76, 0.89, 0.91),
    "ice": (0.80, 0.85, 0.88),
    "petrol": (0.12, 0.36, 0.44),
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
        {k: v if isinstance(v, str) else values(np.atleast_1d(v)) for k, v in attrs.items()},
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
        triangles.extend((start, start + i, start + i + 1) for i in range(1, len(pts) - 1))

    def loft(self, mat, rings):
        # Ordered rings progress in the direction of their outward end normal.
        self.face(mat, rings[0][::-1])
        for a, b in itertools.pairwise(rings):
            for i in range(len(a)):
                j = (i + 1) % len(a)
                self.face(mat, (a[i], a[j], b[j], b[i]))
        self.face(mat, rings[-1])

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
                i * half_u * u + j * half_v * v for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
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


def wheel(part, x, side):
    # Revolved tire shoulder and sidewall, recessed rim and five split spokes.
    n = 24

    def rings(profile):
        return [
            [
                (
                    x + r * cos(2 * pi * i / n),
                    side * 0.814 + lateral,
                    0.35 - r * sin(2 * pi * i / n),
                )
                for i in range(n)
            ]
            for lateral, r in profile
        ]

    part.loft(
        "rubber",
        rings(
            [
                (-0.114, 0.258),
                (-0.103, 0.319),
                (-0.074, 0.34),
                (0.074, 0.34),
                (0.103, 0.319),
                (0.114, 0.258),
            ]
        ),
    )
    front = side * 0.932
    part.bar("alloy", (x, front - side * 0.012, 0.35), (x, front, 0.35), 0.471, sides=24)
    part.bar("graphite", (x, front, 0.35), (x, front + side * 0.004, 0.35), 0.405, sides=20)
    for i in range(5):
        angle = 2 * pi * i / 5
        a = (x + 0.038 * cos(angle), front + side * 0.012, 0.35 + 0.038 * sin(angle))
        for offset in (-0.11, 0.11):
            b = (
                x + 0.21 * cos(angle + offset),
                front + side * 0.013,
                0.35 + 0.21 * sin(angle + offset),
            )
            part.bar("alloy", a, b, 0.034, 0.023)
    part.bar("aluminum", (x, front, 0.35), (x, front + side * 0.023, 0.35), 0.112, sides=12)


# Station 04, forward axle, operator-facing side of the white body shell.
WHEEL_HUB = np.array([BAYS[3] + 1.36, LINE_Y - 0.814, 0.42 + 0.35])
WHEEL_START = np.array([-2.05, -0.91, 0.34])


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
        camera(world, "wheel_fit_view", [5.86, 1.03, 1.46], [4.10, 1.97, 0.78], 46)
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


def vehicle(trimmed):
    p = Part()
    # Longitudinal stations make the shoulder line and a genuinely recessed arch
    # at each wheel. Underbody depth and hood taper towards both bumpers.
    contour = [
        (-2.20, 0.74, 0.76),
        (-2.05, 0.87, 0.94),
        (-1.68, 0.925, 1.005),
        (-0.80, 0.935, 1.025),
        (0.43, 0.93, 0.985),
        (1.2, 0.92, 0.922),
        (1.84, 0.87, 0.846),
        (2.14, 0.79, 0.765),
        (2.23, 0.70, 0.70),
    ]

    def shape(x):
        return tuple(np.interp(x, [v[0] for v in contour], [v[i] for v in contour]) for i in (1, 2))

    stations = {v[0] for v in contour}
    for center in (-1.36, 1.36):
        stations.update(center + 0.395 * cos(i * pi / 14) for i in range(15))
    rings = []
    for x in sorted(stations):
        w, h = shape(x)
        dx = min(abs(x - 1.36), abs(x + 1.36))
        bottom = 0.205 if dx > 0.395 else 0.345 + sqrt(max(0, 0.395**2 - dx**2))
        # Taper inboard near the sill and bevel the top edge of the fender.
        rings.append(
            [
                (x, -w + 0.07, bottom),
                (x, w - 0.07, bottom),
                (x, w, bottom + 0.055),
                (x, w - 0.012, h - 0.064),
                (x, w - 0.08, h),
                (x, -w + 0.08, h),
                (x, -w + 0.012, h - 0.064),
                (x, -w, bottom + 0.055),
            ]
        )
    # Keep the cockpit open between the pillars.
    p.face("paint", rings[0][::-1])
    for a, b in itertools.pairwise(rings):
        for i in range(8):
            if i == 4 and -1.68 < (a[0][0] + b[0][0]) / 2 < 1.2:
                continue
            j = (i + 1) % 8
            p.face("paint", (a[i], a[j], b[j], b[i]))
    p.face("paint", rings[-1])
    roof = [
        (-1.57, 0.60, 1.43),
        (-1.36, 0.68, 1.493),
        (-0.52, 0.695, 1.525),
        (0.27, 0.67, 1.505),
        (0.45, 0.63, 1.46),
    ]
    p.loft(
        "paint",
        [
            [(x, -w, z - 0.046), (x, w, z - 0.046), (x, w - 0.035, z), (x, -w + 0.035, z)]
            for x, w, z in roof
        ],
    )
    for side in (-1, 1):
        for a, b, width in [
            ((1.08, 0.82, 0.955), (0.42, 0.637, 1.466), 0.068),
            ((-0.47, 0.86, 1.0), (-0.50, 0.675, 1.503), 0.077),
            ((-1.97, 0.78, 0.955), (-1.48, 0.634, 1.455), 0.13),
        ]:
            p.bar("paint", (a[0], side * a[1], a[2]), (b[0], side * b[1], b[2]), width, 0.073)
        p.bar("graphite", (-1.86, side * 0.85, 1.00), (0.97, side * 0.827, 0.965), 0.035, 0.035)
        # Door shut lines and the lower stamped crease sit on the side skin.
        for x in (-0.52, 0.88):
            w, h = shape(x)
            p.bar(
                "graphite",
                (x, side * (w - 0.004), h - 0.075),
                (x - 0.052, side * (w - 0.009), 0.33),
                0.011,
                0.010,
            )
        p.bar("alloy", (-0.91, side * 0.93, 0.39), (0.90, side * 0.917, 0.36), 0.022, 0.025)
        for x in (-1.25, -0.30):
            p.box("graphite", (x, side * 0.928, 0.895), (0.156, 0.022, 0.027))
        p.bar("graphite", (0.83, side * 0.842, 0.985), (0.79, side * 0.976, 1.02), 0.044)
        p.box("paint", (0.79, side * 1.004, 1.04), (0.183, 0.14, 0.087))
        # Hood swage, headlamp, dark inlay and tail lamp follow the fascia corners.
        for mat, z, width in [("graphite", 0.736, 0.092), ("lens", 0.759, 0.036)]:
            p.bar(mat, (2.21, side * 0.355, z), (2.06, side * 0.782, z + 0.034), 0.047, width)
        p.bar("red", (-2.18, side * 0.43, 0.79), (-2.08, side * 0.81, 0.82), 0.065, 0.073)
        p.bar("graphite", (-0.91, side * 0.885, 0.27), (0.92, side * 0.885, 0.27), 0.068, 0.064)
        if trimmed:
            for x in (-1.36, 1.36):
                wheel(p, x, side)
        else:
            for x in (-1.36, 1.36):
                p.bar("graphite", (x, side * 0.70, 0.35), (x, side * 0.85, 0.35), 0.31, sides=16)
                p.bar("alloy", (x, side * 0.85, 0.35), (x, side * 0.87, 0.35), 0.14, sides=12)
        for x in (-0.94, 0.04):
            p.box("seat", (x, side * 0.395, 0.65), (0.47, 0.42, 0.12))
            p.bar(
                "seat", (x - 0.17, side * 0.395, 0.66), (x - 0.29, side * 0.395, 1.015), 0.41, 0.112
            )
            p.box("seat", (x - 0.30, side * 0.395, 1.092), (0.107, 0.223, 0.126))
    p.box("graphite", (0, 0, 0.52), (3.1, 1.44, 0.14))
    p.box("graphite", (0.82, 0, 0.89), (0.37, 1.52, 0.14))
    if trimmed:
        # Slightly recessed windshield; open side windows reveal the seats.
        p.loft(
            "glass",
            [
                [
                    (1.055, -0.785, 0.971),
                    (1.055, 0.785, 0.971),
                    (0.436, 0.615, 1.452),
                    (0.436, -0.615, 1.452),
                ],
                [
                    (1.063, -0.785, 0.973),
                    (1.063, 0.785, 0.973),
                    (0.444, 0.615, 1.454),
                    (0.444, -0.615, 1.454),
                ],
            ],
        )
        # Reflected roof bars run across the raked windshield.
        for frac in (0.27, 0.34):
            x = 1.063 + frac * (0.444 - 1.063)
            z = 0.973 + frac * (1.454 - 0.973)
            w = 0.785 + frac * (0.615 - 0.785)
            p.bar(
                "glint",
                (x + 0.005, -w * 0.96, z + 0.004),
                (x + 0.005, w * 0.96, z + 0.004),
                0.013,
                0.011,
            )
        for side in (-1, 1):
            # Tinted rear quarter windows; the front side windows stay rolled down.
            points = [
                (-1.83, 0.775, 1.020),
                (-0.535, 0.824, 1.024),
                (-0.55, 0.65, 1.470),
                (-1.43, 0.625, 1.430),
            ]
            ring = [(x, side * y, z) for x, y, z in points]
            if side > 0:
                ring.reverse()
            p.loft("glass", [ring, [(x, y + side * 0.012, z) for x, y, z in ring]])
    else:
        # Raised rear liftgate with glazing aperture on the unfinished shell.
        for s in (-1, 1):
            p.bar("paint", (-1.53, 0.61 * s, 1.44), (-2.16, 0.65 * s, 1.80), 0.058, 0.061)
            p.bar("graphite", (-1.89, 0.71 * s, 1.02), (-2.07, 0.62 * s, 1.69), 0.022, sides=6)
        p.box("paint", (-2.20, 0, 1.79), (0.19, 1.36, 0.06))
    # Tapered hood stamping and visible shut lines between hood and fenders.
    for sign in (-1, 1):
        for x1, x2 in zip((1.08, 1.20, 1.84), (1.20, 1.84, 2.14)):
            w1, h1 = shape(x1)
            w2, h2 = shape(x2)
            p.bar(
                "graphite",
                (x1, sign * (w1 - 0.125), h1 + 0.004),
                (x2, sign * (w2 - 0.145), h2 + 0.004),
                0.012,
                0.011,
            )
        p.bar("paint", (1.14, sign * 0.59, 0.934), (2.07, sign * 0.42, 0.790), 0.035, 0.018)
        p.bar("graphite", (2.164, sign * 0.57, 0.49), (2.13, sign * 0.77, 0.50), 0.06, 0.095)
        for z in (0.493, 0.522):
            p.bar(
                "aluminum", (2.197, sign * 0.57, z), (2.16, sign * 0.748, z + 0.009), 0.012, 0.013
            )
    if trimmed:
        # Backlight and the painted lower hatch close the rear on finished cars.
        p.loft(
            "glass",
            [
                [
                    (-1.91, -0.73, 0.993),
                    (-1.51, -0.605, 1.432),
                    (-1.51, 0.605, 1.432),
                    (-1.91, 0.73, 0.993),
                ],
                [
                    (-1.92, -0.73, 0.995),
                    (-1.52, -0.605, 1.434),
                    (-1.52, 0.605, 1.434),
                    (-1.92, 0.73, 0.995),
                ],
            ],
        )
    p.box("graphite", (2.208, 0, 0.53), (0.051, 1.25, 0.182))
    for z in (0.48, 0.53, 0.58):
        p.box("frame", (2.237, 0, z), (0.014, 1.13, 0.012))
    p.box("paper", (2.247, 0, 0.62), (0.017, 0.32, 0.067))
    p.box("rubber", (-2.18, 0, 0.43), (0.069, 1.42, 0.090))
    return p


def portal():
    p = Part()
    for side in (-1, 1):
        y = side * 2.08
        p.box("frame", (0, y, 0.10), (0.36, 0.34, 0.20))
        p.box("porcelain", (0, y, 1.34), (0.17, 0.18, 2.50))
        p.box("aluminum", (0, y - side * 0.096, 1.56), (0.082, 0.017, 1.90))
        p.bar("porcelain", (0, y, 2.56), (0, side * 1.30, 3.55), 0.18, 0.18)
        p.bar("lamp", (0.104, y - side * 0.091, 2.52), (0.104, side * 1.28, 3.52), 0.066, 0.047)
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
            p.box("paper", (x, -0.282, z + 0.081), (0.19, 0.012, 0.057))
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
        p.box("mint", (-0.047, -0.306, 1.30 + 0.047 * k), (0.18 - 0.035 * k, 0.008, 0.015))
    for x, mat in ((-0.17, "red"), (0, "mint"), (0.17, "amber")):
        p.bar(mat, (x, -0.265, 0.99), (x, -0.296, 0.99), 0.048, sides=10)
    p.bar("frame", (0.20, 0, 1.75), (0.20, 0, 1.99), 0.034, sides=8)
    for i, mat in enumerate(("red", "amber", "mint")):
        p.bar(mat, (0.20, 0, 1.98 + i * 0.06), (0.20, 0, 2.032 + i * 0.06), 0.068, sides=12)
    return p


def service_drop():
    p = Part()
    p.box("frame", (0, 0, 3.67), (0.52, 0.25, 0.19))
    p.bar("amber", (0, -0.115, 3.45), (0, 0.115, 3.45), 0.37, sides=16)
    p.bar("graphite", (0, -0.123, 3.45), (0, -0.118, 3.45), 0.23, sides=16)
    points = [
        (0.064 * cos(i * pi / 6), 0.064 * sin(i * pi / 6), 3.29 - i * 0.013) for i in range(85)
    ]
    for a, b in itertools.pairwise(points):
        p.bar("cyan", a, b, 0.019, sides=6)
    p.bar("graphite", points[-1], (0.04, 0, 1.89), 0.024, sides=6)
    p.box("amber", (0.04, 0, 1.83), (0.16, 0.064, 0.076))
    return p


def building():
    p = Part()
    for y in (-9, 9):
        p.box("porcelain", (0, y, 1.55), (40, 0.15, 3.10))
        p.box("daylight", (0, y, 4.55), (40, 0.13, 3.0))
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
        world, "camera", name=name, pos=eye, xyaxes=[*right, *np.cross(right, forward)], fovy=fovy
    )


def signage(asset, world, number, x):
    # Independent plates keep the numbered station graphics readable from the aisle.
    mat = f"bay_sign_{number}"
    file = Path(__file__).with_name("signs") / f"{number:02d}.png"
    element(asset, "texture", name=mat, type="2d", file=str(file.resolve()))
    element(
        asset, "material", name=mat, texture=mat, texuniform="false", emission=0.17, specular=0.1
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
    element(asset, "texture", name="line_concrete", type="2d", file=str(floor_texture.resolve()))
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
        glossy = mat in ("ice", "petrol", "copper", "slate", "glass", "alloy")
        emission = {"lamp": 0.65, "daylight": 0.34, "lens": 0.19, "mint": 0.27}.get(mat, 0)
        element(
            asset,
            "material",
            name="line_" + mat,
            rgba=[*rgb, 1],
            specular=0.46 if glossy else 0.12,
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
    element(visual, "map", znear=0.006, zfar=18, fogstart=12, fogend=18, shadowscale=4.8)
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
        zip(BAYS, ("slate", "ice", "copper", "ice", "petrol", "slate"))
    ):
        parts["carrier"].place(world, "carrier", (x, LINE_Y, 0))
        name = "shell" if index in (0, 3, 4) else "finished"
        parts[name].place(world, name, (x, LINE_Y, 0.42), paint)
        for offset in (-1.6, 1.6):
            parts["portal"].place(world, "portal", (x + offset, LINE_Y, 0))
        parts["reel"].place(world, "reel", (x + 0.85, LINE_Y - 1.65, 0))
        for cart_y in (-1.28, 6.15):
            parts["cart"].place(world, "cart", (x - 0.55, cart_y, 0))
        parts["rack"].place(world, "rack", (x, -6.50, 0))
        parts["controls"].place(world, "controls", (x - 1.6, LINE_Y + 2.65, 0))
        signage(asset, world, index + 1, x + 1.6)
    camera(world, "station_view", (2.38, -2.12, 1.73), (0, 0.38, 0.99), 45)
    camera(world, "line_overview", (12.4, -5.30, 3.83), (-3, 2.05, 1.25), 58)
    camera(world, "inspection_aisle", (17.5, 0.20, 1.65), (-7, 2.6, 1.43), 54)
