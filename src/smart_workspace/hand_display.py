import argparse
import json
import time
import tkinter as tk
from math import hypot, isfinite
from pathlib import Path

import cv2
from cv2.typing import MatLike

from smart_workspace.cursor_mapping import HandPose, extract_palm_pose
from smart_workspace.desktop_controls import DesktopCursor
from smart_workspace.gesture_engine import GestureAction, GestureEngine
from smart_workspace.gesture_model import GestureModel, load_gesture_model
from smart_workspace.gestures import PoseName, Signal, classify_hand_pose, detect_pinch, threshold_signal
from smart_workspace.hand_tracking import create_landmarker, track_hands, vision
from smart_workspace.pinch_features import pinch_features
from smart_workspace.pinch_model import PinchModel, load_pinch_model
from smart_workspace.pose_features import pose_features
from smart_workspace.workspace_view import WorkspaceView


def select_active_hand(
    hands: list,
    camera_size: tuple[int, int],
    last_pose: HandPose | None,
) -> tuple[list | None, HandPose | None]:
    """Choose the tracked hand, keeping a lock on the active hand if a second hand enters view."""
    if not hands:
        return None, None
    if len(hands) == 1:
        hand = hands[0]
        landmarks = [(point.x, point.y) for point in hand]
        return hand, extract_palm_pose(landmarks, camera_size)
    if last_pose is None:
        return None, None

    best_hand = None
    best_pose = None
    best_distance = float("inf")
    for hand in hands:
        landmarks = [(point.x, point.y) for point in hand]
        pose = extract_palm_pose(landmarks, camera_size)
        if pose is None:
            continue
        distance = hypot(pose.x - last_pose.x, pose.y - last_pose.y)
        if distance < best_distance:
            best_distance = distance
            best_hand = hand
            best_pose = pose
    return best_hand, best_pose


def read_hand_prediction(
    hand: list | None,
    camera_size: tuple[int, int],
    model: PinchModel | GestureModel | None,
) -> tuple[Signal, float | None, PoseName | None]:
    if hand is None:
        return None, None, None

    width, height = camera_size
    landmarks_2d = [(point.x, point.y) for point in hand]

    if isinstance(model, GestureModel):
        features = pose_features(landmarks_2d, width, height)
        if features is None:
            return None, None, None
        signal, measurement = model.predict_pinch_signal(features)
        fallback = classify_hand_pose(landmarks_2d, camera_size, pinch_signal=signal)
        pose_name, _, _ = model.predict_pose(features, fallback_pose=fallback)
        if signal == "close":
            pose_name = "pinch"
        return signal, measurement, pose_name

    if isinstance(model, PinchModel):
        landmarks_3d = [[point.x, point.y, point.z] for point in hand]
        features = pinch_features(landmarks_3d, width, height)
        signal, measurement = (None, None) if features is None else model.predict(features)
        pose_name = classify_hand_pose(landmarks_2d, camera_size, pinch_signal=signal)
        return signal, measurement, pose_name

    scale = min(1.0, 560 / width, 420 / height)
    # Keep the distance rule on a fixed pixel grid as the dashboard resizes.
    rule_width, rule_height = round(width * scale), round(height * scale)
    points = [(int(point.x * rule_width), int(point.y * rule_height)) for point in hand]
    measurement = detect_pinch(points)
    if measurement is None:
        return None, None, None
    _, ratio = measurement
    signal = threshold_signal(ratio)
    pose_name = classify_hand_pose(landmarks_2d, camera_size, pinch_signal=signal)
    return signal, ratio, pose_name


def draw_camera_preview(
    frame: MatLike,
    result: vision.HandLandmarkerResult,
    area_size: tuple[int, int],
    active_pose: HandPose | None = None,
    action: GestureAction | None = None,
) -> MatLike:
    height, width = frame.shape[:2]
    area_width, area_height = area_size
    scale = min(area_width / width, area_height / height)
    preview_width = max(1, round(width * scale))
    preview_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    preview = cv2.resize(frame, (preview_width, preview_height), interpolation=interpolation)

    mint = (189, 230, 125)  # BGR
    amber = (126, 198, 249)  # BGR
    sky = (242, 198, 118)    # BGR
    for hand in result.hand_landmarks:
        points = [
            (round(point.x * preview_width), round(point.y * preview_height))
            for point in hand
        ]
        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(preview, points[connection.start], points[connection.end], mint, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(preview, point, 3, (239, 249, 242), cv2.FILLED, cv2.LINE_AA)

    if active_pose is not None:
        anchor = (round(active_pose.x * scale), round(active_pose.y * scale))
        ring_color = mint
        if action is not None and action.active_gesture:
            text = action.active_gesture.lower()
            if "scroll" in text:
                ring_color = sky
            elif "fist" in text or "minimized" in text or "desktop" in text:
                ring_color = amber

        cv2.circle(preview, anchor, 8, (24, 17, 12), 3, cv2.LINE_AA)
        cv2.circle(preview, anchor, 8, ring_color, 2, cv2.LINE_AA)
        cv2.circle(preview, anchor, 2, (239, 249, 242), cv2.FILLED, cv2.LINE_AA)

        if action is not None and action.fist_progress > 0.0:
            sweep = round(360 * min(max(action.fist_progress, 0.0), 1.0))
            cv2.ellipse(
                preview,
                anchor,
                (18, 18),
                -90,
                0,
                sweep,
                amber,
                3,
                cv2.LINE_AA,
            )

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
        model: PinchModel | GestureModel | None,
        evaluation: tuple[tuple[str, str], ...],
    ) -> None:
        self.root = root
        self.camera = camera
        self.landmarker = landmarker
        self.desktop_cursor = desktop_cursor
        self.model = model
        self.enabled = False
        self.stopped = False
        self._last_pose: HandPose | None = None
        self._preview_engine = GestureEngine()
        self.frame_error: Exception | None = None
        self.view = WorkspaceView(root, model, evaluation, self.toggle_live)
        root.bind("c", lambda _: self.toggle_live())
        root.bind("q", lambda _: root.quit())
        root.protocol("WM_DELETE_WINDOW", root.quit)

    def toggle_live(self) -> None:
        self.desktop_cursor.reset()
        self._preview_engine.reset()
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
            self._last_pose = None
            self._preview_engine.reset()
            if self.enabled:
                self.desktop_cursor.reset()
                self.enabled = False
                self.stopped = True
            self.view.show_control(False, False, stopped=self.stopped)
            self.view.show_tracking("Camera unavailable")
            self.view.show_prediction(None)
            self.view.show_gesture_state(None, GestureAction(), dragging=False)
            self.view.show_camera_unavailable()
            return 250

        frame = cv2.flip(frame, 1)
        timestamp_ms = time.monotonic_ns() // 1_000_000
        result = track_hands(self.landmarker, frame, timestamp_ms)
        height, width = frame.shape[:2]
        hands = result.hand_landmarks
        active_hand, pose = select_active_hand(hands, (width, height), self._last_pose)
        self._last_pose = pose
        signal, measurement, pose_name = read_hand_prediction(active_hand, (width, height), self.model)

        if active_hand is not None:
            if len(hands) > 1:
                tracking = "Locked on active hand"
            else:
                tracking = "One hand tracked" if signal is not None else "Hand pose unavailable"
        else:
            tracking = "Use one hand at a time" if hands else "Show one hand"

        if self.enabled:
            self.enabled = self.desktop_cursor.update_signal(
                pose, signal, timestamp_ms, pose_name=pose_name
            )
            self.stopped = not self.enabled
            action = self.desktop_cursor.last_action
        else:
            action = self._preview_engine.update(
                pose, pose_name, timestamp_ms, dragging=(signal == "close")
            )

        self.view.show_control(
            self.enabled,
            self.desktop_cursor.dragging,
            stopped=self.stopped,
            active_gesture=action.active_gesture,
        )
        self.view.show_tracking(tracking)
        self.view.show_prediction(signal, measurement)
        self.view.show_gesture_state(pose_name, action, dragging=self.desktop_cursor.dragging)
        self.view.show_camera(
            draw_camera_preview(frame, result, self.view.camera_size(), pose, action)
        )
        return 15


def main() -> None:
    parser = argparse.ArgumentParser(description="Control your desktop with hand gestures.")
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--pinch-model", type=Path, help="Use a trained Random Forest for pinch")
    model_group.add_argument(
        "--gesture-model",
        type=Path,
        help="Use a trained multi-class Random Forest for all gestures",
    )
    args = parser.parse_args()
    model: PinchModel | GestureModel | None = None
    evaluation: tuple[tuple[str, str], ...] = ()
    model_path = args.gesture_model or args.pinch_model
    if model_path is not None:
        try:
            model = (
                load_gesture_model(args.gesture_model)
                if args.gesture_model is not None
                else load_pinch_model(args.pinch_model)
            )
        except ModuleNotFoundError as error:
            if error.name != "sklearn":
                raise
            parser.exit(1, "Use uv run --with-requirements requirements-training.txt to load the forest.\n")
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        evaluation = load_evaluation(model_path)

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
            desktop_cursor.reset()
        finally:
            camera.release()
            if root is not None:
                root.destroy()


if __name__ == "__main__":
    main()
