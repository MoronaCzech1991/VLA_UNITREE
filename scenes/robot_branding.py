"""Conformal Volkswagen front badge and front/rear lettering for the simulated torso."""

from pathlib import Path
from xml.etree import ElementTree as ET


def apply_branding(root, physics_only):
    torso = root.find(".//body[@name='torso_link']")
    asset = root.find("asset")
    for geom in torso.findall("geom[@mesh='logo_link']"):
        torso.remove(geom)
    original = asset.find("mesh[@file='logo_link.STL']")
    if original is not None:
        asset.remove(original)
    if physics_only:
        return
    folder = Path(__file__).with_name("branding").resolve()
    ET.SubElement(
        asset,
        "texture",
        name="vw_badge_image",
        type="2d",
        file=str(folder / "vw_roundel.png"),
    )
    ET.SubElement(
        asset,
        "material",
        name="vw_enamel",
        texture="vw_badge_image",
        rgba="1 1 1 1",
        specular=".23",
        shininess=".48",
    )
    ET.SubElement(
        asset, "material", name="vw_ink", rgba=".025 .052 .080 1", specular=".13"
    )
    for name in ("roundel", "wordmark_front", "wordmark_back"):
        ET.SubElement(
            asset,
            "mesh",
            name=f"vw_{name}",
            file=str(folder / f"{name}.obj"),
            inertia="convex",
        )
        ET.SubElement(
            torso,
            "geom",
            name=f"vw_{name}",
            type="mesh",
            mesh=f"vw_{name}",
            material="vw_enamel" if name == "roundel" else "vw_ink",
            group="2",
            contype="0",
            conaffinity="0",
            mass="0",
        )
