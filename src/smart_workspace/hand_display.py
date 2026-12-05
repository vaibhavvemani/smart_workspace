import argparse
import json
import time
import tkinter as tk
from math import isfinite
from pathlib import Path

import cv2
from cv2.typing import MatLike

from smart_workspace.cursor_mapping import CAMERA_BOX
from smart_workspace.desktop_controls import DesktopCursor
from smart_workspace.gestures import Signal, detect_pinch, threshold_signal
from smart_workspace.hand_tracking import create_landmarker, track_hands, vision
from smart_workspace.pinch_features import pinch_features
from smart_workspace.pinch_model import PinchModel, load_pinch_model
from smart_workspace.workspace_view import WorkspaceView


def read_prediction(
    result: vision.HandLandmarkerResult,
    camera_size: tuple[int, int],
    model: PinchModel | None,
) -> tuple[Signal, float | None]:
    if len(result.hand_landmarks) != 1:
        return None, None

    hand = result.hand_landmarks[0]
    if model is not None:
        landmarks = [[point.x, point.y, point.z] for point in hand]
        features = pinch_features(landmarks, *camera_size)
        return (None, None) if features is None else model.predict(features)

    width, height = camera_size
    scale = min(1.0, 560 / width, 420 / height)
    # Keep the distance rule on a fixed pixel grid as the dashboard resizes.
    rule_width, rule_height = round(width * scale), round(height * scale)
    points = [(int(point.x * rule_width), int(point.y * rule_height)) for point in hand]
    measurement = detect_pinch(points)
    if measurement is None:
        return None, None
    _, ratio = measurement
    return threshold_signal(ratio), ratio


def draw_camera_preview(
    frame: MatLike,
    result: vision.HandLandmarkerResult,
    area_size: tuple[int, int],
) -> MatLike:
    height, width = frame.shape[:2]
    area_width, area_height = area_size
    scale = min(area_width / width, area_height / height)
    preview_width = max(1, round(width * scale))
    preview_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    preview = cv2.resize(frame, (preview_width, preview_height), interpolation=interpolation)

    left, top, right, bottom = CAMERA_BOX
    start = (round(left * preview_width), round(top * preview_height))
    end = (round(right * preview_width), round(bottom * preview_height))
    mint = (189, 230, 125)
    cv2.rectangle(preview, start, end, (24, 17, 12), 3, cv2.LINE_AA)
    cv2.rectangle(preview, start, end, mint, 1, cv2.LINE_AA)

    for hand in result.hand_landmarks:
        points = [
            (round(point.x * preview_width), round(point.y * preview_height))
            for point in hand
        ]
        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(preview, points[connection.start], points[connection.end], mint, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(preview, point, 3, (239, 249, 242), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(preview, points[8], 6, mint, 2, cv2.LINE_AA)

    return preview


def load_evaluation(model_path: Path) -> tuple[tuple[str, str], ...]:
    try:
        report = json.loads(model_path.with_name("evaluation.json").read_text(encoding="utf-8"))
        results = report["random_forest"]
        trials = results["pinch_trials"]
        missed = results["missed_grabs"]
        early = results["early_drops"]
        late = results["late_or_missing_drops"]
        rate = results["accidental_grabs_per_minute"]
        if any(type(value) is not int or value < 0 for value in (trials, missed, early, late)):
            return ()
        if missed > trials or early + late > trials - missed:
            return ()
        if rate is not None and (not isfinite(rate) or rate < 0):
            return ()
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return ()

    return (
        ("Grabs detected", f"{trials - missed} / {trials}" if trials else "—"),
        ("Early / late or missing drops", f"{early} / {late}" if trials else "—"),
        ("Accidental grabs", f"{rate:.2f} / min" if rate is not None else "—"),
    )


class Workspace:
    def __init__(
        self,
        root: tk.Tk,
        camera: cv2.VideoCapture,
        landmarker: vision.HandLandmarker,
        desktop_cursor: DesktopCursor,
        model: PinchModel | None,
        evaluation: tuple[tuple[str, str], ...],
    ) -> None:
        self.root = root
        self.camera = camera
        self.landmarker = landmarker
        self.desktop_cursor = desktop_cursor
        self.model = model
        self.enabled = False
        self.stopped = False
        self.frame_error: Exception | None = None
        self.view = WorkspaceView(root, model, evaluation, self.toggle_live)
        root.bind("c", lambda _: self.toggle_live())
        root.bind("q", lambda _: root.quit())
        root.protocol("WM_DELETE_WINDOW", root.quit)

    def toggle_live(self) -> None:
        if self.enabled:
            self.desktop_cursor.cancel_drag()
        self.enabled = not self.enabled
        self.stopped = False
        self.view.show_control(self.enabled, self.desktop_cursor.dragging)

    def run(self) -> None:
        self.root.after(0, self.tick)
        self.root.mainloop()
        if self.frame_error is not None:
            raise self.frame_error

    def tick(self) -> None:
        try:
            delay = self.update_frame()
        except Exception as error:
            self.frame_error = error
            self.root.quit()
            return
        self.root.after(delay, self.tick)

    def update_frame(self) -> int:
        success, frame = self.camera.read()
        if not success:
            if self.enabled:
                self.desktop_cursor.cancel_drag()
                self.enabled = False
                self.stopped = True
            self.view.show_control(False, False, stopped=self.stopped)
            self.view.show_tracking("Camera unavailable")
            self.view.show_prediction(None)
            self.view.show_camera_unavailable()
            return 250

        frame = cv2.flip(frame, 1)
        timestamp_ms = time.monotonic_ns() // 1_000_000
        result = track_hands(self.landmarker, frame, timestamp_ms)
        height, width = frame.shape[:2]
        signal, measurement = read_prediction(result, (width, height), self.model)

        fingertip = None
        hands = result.hand_landmarks
        if len(hands) == 1:
            index_tip = hands[0][8]
            fingertip = (index_tip.x, index_tip.y)
            tracking = "One hand tracked" if signal is not None else "Hand pose unavailable"
        else:
            tracking = "Use one hand at a time" if hands else "Show one hand"

        if self.enabled:
            self.enabled = self.desktop_cursor.update_signal(fingertip, signal)
            self.stopped = not self.enabled
        self.view.show_control(self.enabled, self.desktop_cursor.dragging, stopped=self.stopped)
        self.view.show_tracking(tracking)
        self.view.show_prediction(signal, measurement)
        self.view.show_camera(draw_camera_preview(frame, result, self.view.camera_size()))
        return 15


def main() -> None:
    parser = argparse.ArgumentParser(description="Control your desktop with hand gestures.")
    parser.add_argument("--pinch-model", type=Path, help="Use a trained Random Forest for pinch")
    args = parser.parse_args()
    model = None
    evaluation = ()
    if args.pinch_model is not None:
        try:
            model = load_pinch_model(args.pinch_model)
        except ModuleNotFoundError as error:
            if error.name != "sklearn":
                raise
            parser.exit(1, "Use uv run --with-requirements requirements-training.txt to load the forest.\n")
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        evaluation = load_evaluation(args.pinch_model)

    desktop_cursor = DesktopCursor()
    camera = cv2.VideoCapture(0)
    root = None
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera 0")
        root = tk.Tk()
        with create_landmarker() as landmarker:
            Workspace(root, camera, landmarker, desktop_cursor, model, evaluation).run()
    finally:
        try:
            desktop_cursor.cancel_drag()
        finally:
            camera.release()
            if root is not None:
                root.destroy()


if __name__ == "__main__":
    main()
