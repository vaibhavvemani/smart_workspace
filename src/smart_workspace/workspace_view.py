import tkinter as tk
from collections.abc import Callable
from tkinter import font, ttk

import cv2
from cv2.typing import MatLike

from smart_workspace.gesture_engine import GestureAction
from smart_workspace.gesture_model import GestureModel
from smart_workspace.gestures import PINCH_RELEASE_THRESHOLD, PINCH_THRESHOLD, PoseName, Signal
from smart_workspace.pinch_model import PinchModel


BACKGROUND = "#10151d"
PANEL = "#171f2b"
PANEL_ACTIVE = "#1d2a38"
PREVIEW = "#0c1118"
BORDER = "#2d3949"
TEXT = "#f0f4fa"
MUTED = "#aab7ca"
ACCENT = "#7de6bd"
WARNING = "#f9c67e"

GESTURES = (
    ("pinch", "Pinch", "Click or drag window", "Available"),
    ("two_finger", "Two-finger swipe", "Scroll content", "Available"),
    ("open_palm", "Open palm swipe", "Switch desktops", "Available"),
    ("closed_fist", "Closed fist", "Hold to minimize", "Available"),
)

SIGNAL_LABELS = {
    "close": "Pinch",
    "open": "Open hand",
    "hold": "Between thresholds",
    None: "Awaiting a usable hand pose",
}

POSE_LABELS: dict[PoseName | None, str] = {
    "pinch": "Pinch",
    "two_finger": "Two-finger scroll",
    "open_palm": "Open palm",
    "closed_fist": "Closed fist",
    "neutral": "Neutral hand",
    None: "No hand",
}


class WorkspaceView:
    def __init__(
        self,
        root: tk.Tk,
        model: PinchModel | GestureModel | None,
        evaluation: tuple[tuple[str, str], ...],
        toggle_live: Callable[[], None],
    ) -> None:
        self.root = root
        self.model = model
        self.image: tk.PhotoImage | None = None
        self.family = font.nametofont("TkDefaultFont", root).actual("family")
        self._gesture_cards: dict[str, tuple[tk.Frame, tk.Label, tk.Label, tk.Label]] = {}
        root.title("Smart Workspace")
        root.configure(background=BACKGROUND)
        root.geometry("1060x750")
        root.minsize(840, 670)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(
            "Live.TButton", font=(self.family, 12, "bold"), padding=(16, 8),
            background=ACCENT, foreground=PREVIEW, bordercolor=ACCENT,
            lightcolor=ACCENT, darkcolor=ACCENT, focuscolor=PREVIEW,
        )
        style.map("Live.TButton", background=[("pressed", "#58c899"), ("active", "#a0efcf")])
        style.configure(
            "Pinch.Horizontal.TProgressbar", background=ACCENT, troughcolor=BORDER,
            bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT, thickness=6,
        )

        content = tk.Frame(root, background=BACKGROUND, padx=24, pady=18)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(1, weight=1)

        header = tk.Frame(content, background=BACKGROUND)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 15))
        self.label(header, "Smart Workspace", 25, bold=True).pack(side="left")
        self.live_button = ttk.Button(header, style="Live.TButton", command=toggle_live)
        self.live_button.pack(side="right")
        self.live_status = self.label(header, "", 12, bold=True)
        self.live_status.pack(side="right", padx=(0, 14))

        dashboard = tk.Frame(content, background=BACKGROUND)
        dashboard.grid(row=1, column=0, sticky="nsew")
        dashboard.columnconfigure(0, weight=1)
        dashboard.columnconfigure(1, minsize=314)
        dashboard.rowconfigure(0, weight=1)

        camera = self.panel(dashboard)
        camera.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        camera_header = tk.Frame(camera, background=PANEL)
        camera_header.pack(fill="x", pady=(0, 10))
        self.label(camera_header, "Camera", 15, bold=True).pack(side="left")
        self.tracking = self.label(camera_header, "", 11, color=MUTED)
        self.tracking.pack(side="right")

        self.camera_area = tk.Frame(camera, background=PREVIEW)
        self.camera_area.pack(fill="both", expand=True)
        self.preview = self.label(self.camera_area, "Waiting for camera", 13, color=MUTED)
        self.preview.place(relx=0.5, rely=0.5, anchor="center")
        self.label(
            camera,
            "Steer anywhere · Pinch to click or drag any window · Two fingers to scroll · Flick palm to switch desktops · Hold fist to minimize.",
            10,
            color=MUTED,
        ).pack(anchor="w", pady=(10, 0))

        sidebar = tk.Frame(dashboard, background=BACKGROUND)
        sidebar.grid(row=0, column=1, sticky="nsew")
        self.build_detection(sidebar)
        self.build_evaluation(sidebar, evaluation)

        library = tk.Frame(content, background=BACKGROUND)
        library.grid(row=2, column=0, sticky="ew", pady=(15, 0))
        self.label(library, "Gesture library", 15, bold=True).grid(
            row=0, column=0, columnspan=len(GESTURES), sticky="w", pady=(0, 8),
        )
        for column, (key, name, action, status) in enumerate(GESTURES):
            library.columnconfigure(column, weight=1, uniform="gestures")
            gesture = self.panel(library, padx=12, pady=9)
            gesture.grid(
                row=1, column=column, sticky="nsew",
                padx=(0, 9 if column < len(GESTURES) - 1 else 0),
            )
            color = ACCENT if status == "Available" else MUTED
            status_lbl = self.label(gesture, status, 10, color=color, bold=True)
            status_lbl.pack(anchor="w")
            name_lbl = self.label(gesture, name, 13, bold=True)
            name_lbl.pack(anchor="w", pady=(3, 0))
            action_lbl = self.label(gesture, action, 11, color=MUTED)
            action_lbl.pack(anchor="w")
            self._gesture_cards[key] = (gesture, status_lbl, name_lbl, action_lbl)

        self.label(content, "C  Toggle live control      Q  Quit", 11, color=MUTED).grid(
            row=3, column=0, sticky="e", pady=(10, 0),
        )
        self.show_control(False, False)
        self.show_tracking("Waiting for camera")
        self.show_prediction(None)
        self.show_gesture_state(None, GestureAction(), dragging=False)

    def label(
        self, parent: tk.Frame, value: str, size: int, *, color: str = TEXT, bold: bool = False,
    ) -> tk.Label:
        return tk.Label(
            parent, text=value, background=parent.cget("background"), foreground=color,
            font=(self.family, size, "bold" if bold else "normal"), anchor="w", padx=0, pady=0,
        )

    @staticmethod
    def panel(parent: tk.Frame, *, padx: int = 15, pady: int = 12) -> tk.Frame:
        return tk.Frame(
            parent, background=PANEL, highlightbackground=BORDER, highlightcolor=BORDER,
            highlightthickness=1, padx=padx, pady=pady,
        )

    def build_detection(self, parent: tk.Frame) -> None:
        detection = self.panel(parent)
        detection.pack(fill="x")
        self.label(detection, "Gesture detection", 15, bold=True).pack(anchor="w")

        model = self.model
        if isinstance(model, GestureModel):
            trained = ", ".join(sorted(g.replace("_", " ") for g in model.trained_gestures))
            source = f"Multi-class forest ({trained})"
        elif model is not None:
            source = "Pinch: Random forest · Others: Pose rules"
        else:
            source = "Pose rules"
        self.label(detection, source, 10, color=MUTED).pack(anchor="w", pady=(2, 9))
        metric = "Pinch probability" if model else "Finger gap / palm width"
        self.label(detection, metric, 11, color=MUTED).pack(anchor="w")
        self.score = self.label(detection, "", 33, color=ACCENT, bold=True)
        self.score.pack(anchor="w")
        self.meter = ttk.Progressbar(
            detection, style="Pinch.Horizontal.TProgressbar", maximum=100,
        )
        if model:
            self.meter.pack(fill="x", pady=(1, 7))
            thresholds = f"Grab ≥ {model.grab_probability:.0%}    Release ≤ {model.release_probability:.0%}"
        else:
            thresholds = f"Grab < {PINCH_THRESHOLD:.2f}×    Release ≥ {PINCH_RELEASE_THRESHOLD:.2f}×"
        self.label(detection, thresholds, 10, color=MUTED).pack(anchor="w")
        self.prediction = self.label(detection, "", 12, bold=True)
        self.prediction.pack(anchor="w", pady=(7, 0))
        self.active_gesture = self.label(detection, "", 11, color=ACCENT)
        self.active_gesture.pack(anchor="w", pady=(3, 0))

    def build_evaluation(
        self, parent: tk.Frame, evaluation: tuple[tuple[str, str], ...],
    ) -> None:
        if self.model is None:
            return
        panel = self.panel(parent)
        panel.pack(fill="x", pady=(12, 0))
        self.label(panel, "Held-out evaluation", 15, bold=True).pack(anchor="w", pady=(0, 5))
        if not evaluation:
            self.label(panel, "Evaluation report unavailable", 11, color=MUTED).pack(anchor="w")
            return
        for label, value in evaluation:
            row = tk.Frame(panel, background=PANEL)
            row.pack(fill="x", pady=2)
            self.label(row, label, 11, color=MUTED).pack(side="left")
            self.label(row, value, 11, bold=True).pack(side="right")

    def show_control(
        self,
        enabled: bool,
        dragging: bool,
        *,
        stopped: bool = False,
        active_gesture: str | None = None,
    ) -> None:
        if stopped:
            state, color = "Desktop control stopped", WARNING
        elif enabled:
            if dragging:
                state, color = "Dragging", ACCENT
            elif active_gesture:
                state, color = active_gesture, ACCENT
            else:
                state, color = "Live control", ACCENT
        else:
            state, color = "Desktop control off", MUTED
        self.live_status.configure(text=state, foreground=color)
        self.live_button.configure(text="Stop live" if enabled else "Start live")

    def show_tracking(self, status: str) -> None:
        self.tracking.configure(text=status)

    def show_prediction(self, signal: Signal, measurement: float | None = None) -> None:
        value = "—"
        if self.model:
            self.meter.configure(value=0 if measurement is None else measurement * 100)
            if measurement is not None:
                value = f"{measurement:.0%}"
        elif measurement is not None:
            value = f"{measurement:.2f}×"
        self.score.configure(text=value)
        self.prediction.configure(text=SIGNAL_LABELS[signal])

    def show_gesture_state(
        self,
        pose_name: PoseName | None,
        action: GestureAction,
        *,
        dragging: bool,
    ) -> None:
        if dragging:
            active_key = "pinch"
            detail = action.active_gesture or "Dragging window"
        elif action.active_gesture:
            detail = action.active_gesture
            if "scroll" in detail.lower():
                active_key = "two_finger"
            elif "desktop" in detail.lower():
                active_key = "open_palm"
            elif "fist" in detail.lower() or "minimized" in detail.lower():
                active_key = "closed_fist"
            else:
                active_key = None
        else:
            active_key = "pinch" if pose_name == "pinch" else None
            detail = f"Pose: {POSE_LABELS[pose_name]}"

        self.active_gesture.configure(
            text=detail,
            foreground=ACCENT if active_key is not None or action.active_gesture else MUTED,
        )

        for key, (card, status_lbl, name_lbl, action_lbl) in self._gesture_cards.items():
            is_active = key == active_key
            bg = PANEL_ACTIVE if is_active else PANEL
            border = ACCENT if is_active else BORDER
            badge = "Active" if is_active else "Available"
            card.configure(background=bg, highlightbackground=border, highlightcolor=border)
            status_lbl.configure(background=bg, text=badge, foreground=ACCENT)
            name_lbl.configure(background=bg)
            action_lbl.configure(background=bg)

    def camera_size(self) -> tuple[int, int]:
        return self.camera_area.winfo_width(), self.camera_area.winfo_height()

    def show_camera(self, frame: MatLike) -> None:
        _, encoded = cv2.imencode(".ppm", frame)
        self.image = tk.PhotoImage(master=self.root, data=encoded.tobytes(), format="ppm")
        self.preview.configure(image=self.image, text="")

    def show_camera_unavailable(self) -> None:
        self.preview.configure(image="", text="Camera feed unavailable")
        self.image = None
