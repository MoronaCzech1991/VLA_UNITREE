"""Optional native viewer for simulated training-data collection."""

from contextlib import contextmanager


class TrainingView:
    def __init__(self, window):
        self.window = window
        self.stage = ""

    def is_running(self):
        return self.window is None or self.window.is_running()

    def sync(self):
        if self.window is not None:
            self.window.sync()


@contextmanager
def training_view(model, data, show):
    if not show:
        yield TrainingView(None)
        return
    import mujoco as mj
    from mujoco import viewer

    with viewer.launch_passive(model, data, show_left_ui=True, show_right_ui=True) as window:
        with window.lock():
            window.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
            window.cam.trackbodyid = model.body("pelvis").id
            window.cam.distance = 3.35
            window.cam.azimuth = 135
            window.cam.elevation = -12
        yield TrainingView(window)
