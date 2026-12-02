"""A native prompt window for the simulated humanoid. Run on the main Python thread."""

import time
import tkinter as tk
from tkinter import ttk

from box_colors import color_hex
from command_language import ENGLISH_HINT, is_english_command


class CommandWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Volkswagen G1 • VLA commands")
        self.root.geometry("480x525")
        self.root.minsize(385, 505)
        self.closed = False
        self.pending = None
        self.last_frame = -1.0
        self.photo = None
        self.target_marker = None
        pane = ttk.Frame(self.root, padding=12)
        pane.pack(fill="both", expand=True)
        ttk.Label(pane, text="G1 head camera").pack(anchor="w")
        self.preview = ttk.Label(pane, anchor="center")
        self.preview.pack(fill="both", expand=True, pady=(4, 8))
        self.colors = ttk.Frame(pane)
        self.colors.pack(fill="x", pady=(0, 7))
        ttk.Label(pane, text="Robot command (English)").pack(anchor="w")
        self.prompt = tk.StringVar()
        self.entry = ttk.Combobox(
            pane, textvariable=self.prompt, state="normal", height=7
        )
        self.entry.pack(fill="x", pady=4)
        self.entry.bind("<Return>", lambda _: self.submit())
        buttons = ttk.Frame(pane)
        buttons.pack(fill="x", pady=(0, 6))
        ttk.Button(buttons, text="Execute", command=self.submit).pack(side="left")
        ttk.Button(buttons, text="Pause", command=lambda: self.request("pause")).pack(
            side="left"
        )
        ttk.Button(
            buttons, text="Reset scene", command=lambda: self.request("reset")
        ).pack(side="right")
        self.status = tk.StringVar(value=ENGLISH_HINT)
        ttk.Label(pane, textvariable=self.status, wraplength=420).pack(anchor="w")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.entry.focus_set()

    def show_colors(self, palette, rgb_values):
        self.entry.configure(
            values=(
                f"Pick up the {palette[0]} box.",
                f"Deliver the {palette[1]} box to dispatch.",
                "Put it on the output bench.",
                "Find the wheel.",
                "Pick up the wheel.",
                "Mount it on the front axle.",
                "Walk to the white SUV.",
                "Walk to the pickup bench.",
                "Wait here.",
            )
        )
        for widget in self.colors.winfo_children():
            widget.destroy()
        ttk.Label(self.colors, text="Box colors").pack(side="left", padx=(0, 8))
        for color, rgb in zip(palette, rgb_values, strict=True):
            tk.Label(self.colors, text="  ", background=color_hex(rgb)).pack(
                side="left"
            )
            # These swatches describe scene materials; they are never fed to the policy.
            ttk.Button(
                self.colors, text=color, command=lambda c=color: self.copy_color(c)
            ).pack(side="left", padx=(3, 10))

    def copy_color(self, color):
        self.root.clipboard_clear()
        self.root.clipboard_append(color)
        self.entry.focus_set()

    def ready(self):
        self.entry.selection_range(0, tk.END)
        self.entry.focus_set()

    def request(self, kind, value=None):
        self.pending = (kind, value)

    def submit(self):
        value = self.prompt.get().strip()
        if not is_english_command(value):
            self.status.set(ENGLISH_HINT)
            return
        self.request("command", value)

    def update(self, rgb=None):
        if self.closed:
            return ("close", None)
        if rgb is not None and time.monotonic() - self.last_frame >= 0.09:
            h, w = rgb.shape[:2]
            if self.target_marker is not None:
                # The overlay is for the operator. The policy receives the original frame.
                x = int(self.target_marker[0] * w)
                y = int(self.target_marker[1] * h)
                rgb = rgb.copy()
                for size, color in [(3, (20, 30, 30)), (1, (80, 255, 160))]:
                    rgb[
                        max(0, y - size) : min(h, y + size + 1),
                        max(0, x - 8) : min(w, x + 9),
                    ] = color
                    rgb[
                        max(0, y - 8) : min(h, y + 9),
                        max(0, x - size) : min(w, x + size + 1),
                    ] = color
            ppm = f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes()
            self.photo = tk.PhotoImage(data=ppm, format="PPM")
            self.preview.configure(image=self.photo)
            self.last_frame = time.monotonic()
        self.root.update()
        if self.closed:
            return ("close", None)
        event, self.pending = self.pending, None
        return event

    def close(self):
        if not self.closed:
            self.closed = True
            self.root.destroy()
