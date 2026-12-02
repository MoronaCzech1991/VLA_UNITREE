"""RGB stream mounted to the head of the simulated G1."""


def onboard_rgb(renderer, data):
    renderer.update_scene(data, camera="g1_head_rgb")
    return renderer.render().copy()


def onboard_rgbd(renderer, data):
    """Capture registered RGB and metric optical depth from the same head-camera pose."""
    rgb = onboard_rgb(renderer, data)
    renderer.enable_depth_rendering()
    try:
        return rgb, renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
