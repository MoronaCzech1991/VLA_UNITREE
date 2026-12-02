"""A native prompt window for the simulated humanoid. Run on the main Python thread."""

import time
import tkinter as tk
from tkinter import ttk


class CommandWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Unitree G1 • VLA commands")
        self.root.geometry("460x478")
        self.root.minsize(385, 440)
        self.closed = False
        self.pending = None
        self.last_frame = -1.0
        self.photo = None
        pane = ttk.Frame(self.root, padding=12)
        pane.pack(fill="both", expand=True)
        ttk.Label(pane, text="G1 head camera").pack(anchor="w")
        self.preview = ttk.Label(pane, anchor="center")
        self.preview.pack(fill="both", expand=True, pady=(4, 8))
        ttk.Label(pane, text="Robot command").pack(anchor="w")
        self.prompt = tk.StringVar()
        self.entry = ttk.Entry(pane, textvariable=self.prompt)
        self.entry.pack(fill="x", pady=4)
        self.entry.bind("<Return>", lambda _: self.submit())
        buttons = ttk.Frame(pane)
        buttons.pack(fill="x", pady=(0, 6))
        ttk.Button(buttons, text="Execute", command=self.submit).pack(side="left")
        ttk.Button(buttons, text="Pause", command=lambda: self.request("pause")).pack(side="left")
        ttk.Button(buttons, text="Reset scene", command=lambda: self.request("reset")).pack(
            side="right"
        )
        self.status = tk.StringVar(value="Enter a command, for example: Vá até o carro.")
        ttk.Label(pane, textvariable=self.status, wraplength=420).pack(anchor="w")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.entry.focus_set()

    def request(self, kind, value=None):
        self.pending = (kind, value)

    def submit(self):
        value = self.prompt.get().strip()
        if value:
            self.request("command", value)

    def update(self, rgb=None):
        if self.closed:
            return ("close", None)
        if rgb is not None and time.monotonic() - self.last_frame >= 0.09:
            h, w = rgb.shape[:2]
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
