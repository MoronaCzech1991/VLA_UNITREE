"""RGB stream mounted to the head of the simulated G1."""


def onboard_rgb(renderer, data):
    renderer.update_scene(data, camera="g1_head_rgb")
    return renderer.render().copy()
