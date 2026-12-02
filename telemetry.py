"""Viewer overlay and CSV telemetry for the simulated task."""
import csv
import time
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj


@contextmanager
def native_window(model, data):
    from mujoco import viewer

    window = viewer.launch_passive(model, data, show_left_ui=True, show_right_ui=True)
    try:
        yield window
    finally:
        # close() signals MuJoCo's rendering thread asynchronously. Let it release
        # the model before Python tears down GLFW and its graphics context.
        window.close()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                if window.m is None:
                    break
            except mj.UnexpectedError:
                break  # The native viewer has already been destroyed.
            time.sleep(0.01)


class Telemetry:
    def __init__(self, viewer, model, data, addresses, mode, device, stream):
        self.viewer = viewer
        self.data = data
        self.addresses = addresses
        self.mode = mode
        self.device = device
        self.stage = "Preparing"
        self.instruction = ""
        self.episode = 0
        self.saved = 0
        self.last = -1.0
        self.start = time.monotonic()
        self.last_display_frame = -1
        self.rate_sample = (0., data.time)
        self.realtime_factor = 0.
        self.policy_ms = 0.
        self.csv = csv.writer(stream)
        self.box_labels = None
        self.wheel = None
        columns = ["elapsed_s", "episode", "stage", "instruction", "saved",
                   "blue_x", "blue_y", "blue_z", "brown_x", "brown_y", "brown_z"]
        if mode == "prompt":
            columns[5:11] = [f"box_{n}_{axis}" for n in ("a", "b") for axis in "xyz"]
            columns.extend(["box_a_color", "box_b_color"])
        if mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "service_wheel_joint") >= 0:
            self.wheel = data.joint("service_wheel_joint").qpos[:3]
            self.fastener = model.equality("wheel_fastener").id
            columns.extend(["wheel_x", "wheel_y", "wheel_z", "wheel_secured"])
        if mode == "prompt":
            columns.extend(["realtime_factor", "policy_ms"])
        self.csv.writerow(columns)
        self.stream = stream

    def is_running(self):
        return self.viewer.is_running()

    def sync(self):
        now = time.monotonic() - self.start
        if self.last < 0 or now - self.last >= 0.12:
            self.last = now
            blue, brown = [self.data.qpos[a:a + 3] for a in self.addresses.values()]
            row = [round(now, 3), self.episode, self.stage, self.instruction,
                   self.saved, *blue, *brown]
            second_color = "Orange" if self.wheel is not None else "Brown"
            first_color = "Blue"
            if self.mode == "prompt":
                first_color, second_color = self.box_labels or ("A", "B")
                row.extend(self.box_labels or ("", ""))
            labels = f"Mode\nPhysics\nEpisode\nStage\nSaved demos\nInstruction\n{first_color} XYZ (m)\n{second_color} XYZ (m)"
            values = "\n".join([self.mode, self.device, str(self.episode), self.stage,
                                str(self.saved), self.instruction,
                                "  ".join(f"{v:.2f}" for v in blue),
                                "  ".join(f"{v:.2f}" for v in brown)])
            if self.wheel is not None:
                secured = bool(self.data.eq_active[self.fastener])
                row.extend([*self.wheel, int(secured)])
                labels += "\nWheel XYZ (m)\nHub fastener"
                values += "\n" + "  ".join(f"{v:.2f}" for v in self.wheel)
                values += "\nSecured" if secured else "\nOpen"
            if self.mode == "prompt":
                wall, sim = self.rate_sample
                if self.data.time < sim:
                    self.rate_sample = (now, self.data.time)
                    self.realtime_factor = 0.
                elif now - wall >= .6:
                    self.realtime_factor = (self.data.time - sim) / (now - wall)
                    self.rate_sample = (now, self.data.time)
                row.extend([round(self.realtime_factor, 3), round(self.policy_ms, 2)])
                labels += "\nSimulation speed\nPolicy tick"
                values += f"\n{self.realtime_factor:.2f}x real time\n{self.policy_ms:.1f} ms"
            self.csv.writerow(row)
            self.stream.flush()
            self.viewer.set_texts((mj.mjtFontScale.mjFONTSCALE_100,
                                   mj.mjtGridPos.mjGRID_BOTTOMLEFT, labels, values))
        # The control loop runs at 50 Hz. The spectator window can present at 30 Hz
        # while the onboard camera, command input and physics keep their own rates.
        display_frame = int(now * 30)
        if self.mode != "prompt" or display_frame != self.last_display_frame:
            self.viewer.sync()
            self.last_display_frame = display_frame


def log_path():
    return Path("runs") / f"telemetry-{time.time_ns()}.csv"
