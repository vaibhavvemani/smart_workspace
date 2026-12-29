import argparse
import time
import tkinter as tk
from math import ceil, isfinite
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from cv2.typing import MatLike

from smart_workspace.gestures import classify_hand_pose, detect_pinch, threshold_signal
from smart_workspace.hand_tracking import create_landmarker, track_hands, vision
from smart_workspace.recording import GestureTrial, Recording, clip_labels

RECORD_BUTTONS = (
    ("pinch", "Record pinch"),
    ("two_finger", "Record two-finger"),
    ("open_palm", "Record open palm"),
    ("closed_fist", "Record closed fist"),
    ("ordinary", "Record ordinary"),
)


class RecorderApp:
    def __init__(
        self, root: tk.Tk, camera: cv2.VideoCapture,
        landmarker: vision.HandLandmarker, args: argparse.Namespace,
    ) -> None:
        self.root = root
        self.camera = camera
        self.landmarker = landmarker
        self.output = args.output
        self.ordinary_duration_ms = round(args.ordinary_seconds * 1_000)
        self.metadata = {
            "participant_id": args.participant,
            "session_id": args.session,
            "camera_index": args.camera,
            "camera_name": args.camera_name,
            "approx_hand_distance_cm": args.distance_cm,
        }
        camera_fps = camera.get(cv2.CAP_PROP_FPS)
        self.video_fps = camera_fps if isfinite(camera_fps) and camera_fps > 0 else 30.0
        self.frame_size: tuple[int, int] | None = None
        self.clip: Recording | None = None
        self.trial: GestureTrial | None = None
        self.review_video: cv2.VideoCapture | None = None
        self.review_frame: int | None = None
        self.gesture_start: int | None = None
        self.gesture_release: int | None = None
        self.image: tk.PhotoImage | None = None

        root.title("Smart Workspace Gesture Recorder")
        root.protocol("WM_DELETE_WINDOW", self.request_close)
        content = ttk.Frame(root, padding=16)
        content.pack(fill="both", expand=True)
        distance_text = f"  ·  {args.distance_cm:g} cm" if args.distance_cm is not None else ""
        ttk.Label(
            content,
            text=f"Participant {args.participant}  ·  Session {args.session}{distance_text}",
        ).pack(anchor="w")
        self.preview = ttk.Label(content, anchor="center")
        self.preview.pack(fill="both", expand=True, pady=10)
        self.status = tk.StringVar(value="Waiting for the camera.")
        ttk.Label(content, textvariable=self.status, wraplength=660).pack(anchor="w", pady=(0, 8))

        self.idle_controls = ttk.Frame(content)
        self.idle_controls.pack(anchor="w")
        for idx, (mode, label) in enumerate(RECORD_BUTTONS):
            ttk.Button(
                self.idle_controls,
                text=label,
                command=lambda m=mode: self.start(m),
            ).pack(side="left", padx=(0, 8 if idx < len(RECORD_BUTTONS) - 1 else 0))

        self.capture_controls = ttk.Frame(content)
        ttk.Button(self.capture_controls, text="Finish recording", command=self.finish).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(self.capture_controls, text="Discard", command=self.discard).pack(side="left")

        self.review_controls = ttk.Frame(content)
        self.frame_text = tk.StringVar()
        ttk.Label(self.review_controls, textvariable=self.frame_text).pack(anchor="w")
        self.timeline = tk.Scale(
            self.review_controls, orient="horizontal", showvalue=False,
            resolution=1, command=self.seek,
        )
        self.timeline.pack(fill="x")
        self.mark_controls = ttk.Frame(self.review_controls)
        self.mark_text = tk.StringVar()
        ttk.Label(self.mark_controls, textvariable=self.mark_text).pack(anchor="w")
        self.mark_start = ttk.Button(
            self.mark_controls, text="Mark gesture start", command=lambda: self.mark("start")
        )
        self.mark_start.pack(side="left", padx=(0, 8))
        self.mark_release = ttk.Button(
            self.mark_controls, text="Mark release", command=lambda: self.mark("release")
        )
        self.mark_release.pack(side="left")
        actions = ttk.Frame(self.review_controls)
        self.mark_controls.pack(fill="x")
        actions.pack(anchor="w", pady=(8, 0))
        self.save_button = ttk.Button(actions, text="Save clip", command=self.save)
        self.save_button.pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Discard clip", command=self.discard).pack(side="left")

    def start(self, mode: str) -> None:
        if self.frame_size is None:
            self.status.set("Waiting for a camera frame.")
            return
        try:
            self.clip = Recording(self.output, mode, self.metadata, self.frame_size, self.video_fps)
        except (OSError, RuntimeError, cv2.error) as error:
            self.status.set(str(error))
            return
        self.trial = None if mode == "ordinary" else GestureTrial(mode)
        self.idle_controls.pack_forget()
        self.capture_controls.pack(anchor="w")
        self.status.set(f"Recording {mode.replace('_', ' ')}.")

    def tick(self) -> None:
        try:
            if self.review_video is None:
                self.capture_frame()
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            if self.clip is not None:
                self.discard()
            self.status.set(str(error))
        self.root.after(15, self.tick)

    def capture_frame(self) -> None:
        success, frame = self.camera.read()
        if not success:
            self.status.set("Camera frame unavailable.")
            if self.trial and self.trial.start_frame is not None and self.trial.release_frame is None:
                self.trial.tracking_interrupted = True
            return

        timestamp_ms = time.monotonic_ns() // 1_000_000
        height, width = frame.shape[:2]
        # Some video backends trim odd dimensions. Track the exact frame that will be saved.
        height -= height % 2
        width -= width % 2
        frame = cv2.flip(frame[:height, :width], 1)
        self.frame_size = (width, height)
        self.show_frame(frame)
        if self.clip is None:
            if self.status.get() in {"Waiting for the camera.", "Camera frame unavailable."}:
                self.status.set("Choose a recording mode.")
            return

        result = track_hands(self.landmarker, frame, timestamp_ms)
        hands = result.hand_landmarks
        ratio = None
        pose_name = None
        if len(hands) == 1:
            points = [(point.x * width, point.y * height) for point in hands[0]]
            pinch = detect_pinch(points)
            if pinch is not None:
                _, ratio = pinch
            landmarks = [(point.x, point.y) for point in hands[0]]
            pose_name = classify_hand_pose(
                landmarks, (width, height), pinch_signal=threshold_signal(ratio)
            )
            tracking_status = "tracked" if (pinch is not None and pose_name is not None) else "invalid_palm"
        else:
            tracking_status = "missing" if not hands else "multiple_hands"

        index, elapsed_ms = self.clip.append(frame, timestamp_ms, hands, tracking_status)
        if self.trial is not None:
            cue = self.trial.observe(index, elapsed_ms, ratio, pose_name=pose_name)
            if cue is None:
                self.finish()
            else:
                self.status.set(cue)
        elif elapsed_ms >= self.ordinary_duration_ms:
            self.finish()
        else:
            remaining = ceil((self.ordinary_duration_ms - elapsed_ms) / 1_000)
            minutes, seconds = divmod(remaining, 60)
            self.status.set(f"Ordinary movement  ·  {minutes}:{seconds:02d} remaining")

    def show_frame(self, frame: MatLike) -> None:
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / width, 460 / height)
        if scale < 1:
            frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        _, encoded = cv2.imencode(".ppm", frame)
        self.image = tk.PhotoImage(master=self.root, data=encoded.tobytes(), format="ppm")
        self.preview.configure(image=self.image)

    def finish(self) -> None:
        if self.clip is None:
            return
        if not self.clip.timestamps_ms:
            self.discard()
            self.status.set("The camera did not capture any frames.")
            return
        self.clip.finish()
        self.review_video = cv2.VideoCapture(str(self.clip.video_path))
        if not self.review_video.isOpened():
            self.discard()
            self.status.set("Could not open the recorded video. Try another clip.")
            return

        self.capture_controls.pack_forget()
        self.review_controls.pack(fill="x")
        self.gesture_start = None
        self.gesture_release = None
        if self.trial is None:
            self.mark_controls.pack_forget()
            self.status.set("Review and save the ordinary movement clip.")
        else:
            gesture_label = self.trial.gesture.replace("_", " ")
            self.mark_start.configure(text=f"Mark {gesture_label} start")
            if not self.mark_controls.winfo_manager():
                self.mark_controls.pack(fill="x", after=self.timeline)
            self.gesture_start = self.trial.start_frame
            self.gesture_release = self.trial.release_frame
            if self.gesture_start is None or self.gesture_release is None:
                self.status.set(f"{gesture_label.capitalize()} incomplete. Mark both boundaries on the video or retry.")
            elif self.trial.tracking_interrupted:
                self.status.set(f"Tracking dropped during the {gesture_label}. Check both marks before saving.")
            else:
                self.status.set("Check the suggested marks. Scrub to a frame to correct either mark.")
        self.timeline.configure(to=len(self.clip.timestamps_ms) - 1)
        first_frame = self.gesture_start if self.gesture_start is not None else 0
        self.timeline.set(first_frame)
        self.seek(str(first_frame))

    def seek(self, value: str) -> None:
        if self.review_video is None or self.clip is None:
            return
        index = min(int(float(value)), len(self.clip.timestamps_ms) - 1)
        self.review_video.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = self.review_video.read()
        self.review_frame = index if success else None
        if success:
            self.show_frame(frame)
            elapsed = self.clip.timestamps_ms[index] / 1_000
            self.frame_text.set(f"Frame {index} of {len(self.clip.timestamps_ms) - 1}  ·  {elapsed:.2f} s")
        else:
            self.frame_text.set(f"Could not read frame {index}.")
        self.refresh_review_controls()

    def mark(self, boundary: str) -> None:
        if self.review_frame is None:
            return
        if boundary == "start":
            self.gesture_start = self.review_frame
        else:
            self.gesture_release = self.review_frame
        self.refresh_review_controls()

    def refresh_review_controls(self) -> None:
        start, release = self.gesture_start, self.gesture_release
        self.mark_text.set(
            f"Start frame {start if start is not None else '—'}"
            f"  ·  Release frame {release if release is not None else '—'}"
        )
        mark_state = "normal" if self.review_frame is not None else "disabled"
        self.mark_start.configure(state=mark_state)
        self.mark_release.configure(state=mark_state)
        has_marks = self.trial is None or (
            start is not None and release is not None and start < release
        )
        self.save_button.configure(state="normal" if has_marks else "disabled")

    def save(self) -> None:
        if self.clip is None:
            return
        try:
            suggestions = self.trial.suggestions() if self.trial is not None else None
            gesture_label = self.trial.gesture if self.trial is not None else "pinch"
            labels = clip_labels(
                len(self.clip.timestamps_ms),
                self.gesture_start,
                self.gesture_release,
                suggestions,
                gesture_label=gesture_label,
            )
            path = self.clip.save(labels)
        except (OSError, ValueError) as error:
            self.status.set(str(error))
            return
        self.clip = None
        self.reset(f"Saved {path.name}")
        print(f"Saved {path.resolve()}", flush=True)

    def discard(self) -> None:
        if self.review_video is not None:
            self.review_video.release()
            self.review_video = None
        if self.clip is not None:
            self.clip.discard()
            self.clip = None
        self.reset("Choose a recording mode.")

    def reset(self, message: str) -> None:
        if self.review_video is not None:
            self.review_video.release()
            self.review_video = None
        self.review_frame = None
        self.trial = None
        self.capture_controls.pack_forget()
        self.review_controls.pack_forget()
        self.idle_controls.pack(anchor="w")
        self.status.set(message)

    def request_close(self) -> None:
        if self.clip is None or messagebox.askyesno(
            "Discard unsaved clip?", "Closing the recorder will discard the current clip.",
            parent=self.root,
        ):
            self.root.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record webcam clips for gesture training.")
    parser.add_argument("--participant", required=True, help="Participant ID, such as P01")
    parser.add_argument("--session", required=True, help="Session ID, such as S01")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--camera-name", help="Camera name to save with the recording")
    parser.add_argument("--distance-cm", type=float, help="Approximate hand-to-camera distance")
    parser.add_argument("--ordinary-seconds", type=float, default=300, help="Ordinary movement duration")
    parser.add_argument("--output", type=Path, default=Path("recordings"), help="Clip directory")
    args = parser.parse_args()
    if not isfinite(args.ordinary_seconds) or args.ordinary_seconds <= 0:
        parser.error("--ordinary-seconds must be a positive number")
    if args.distance_cm is not None and (not isfinite(args.distance_cm) or args.distance_cm <= 0):
        parser.error("--distance-cm must be a positive number")

    root = tk.Tk()
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {args.camera}")
        with create_landmarker() as landmarker:
            app = RecorderApp(root, camera, landmarker, args)
            root.after(0, app.tick)
            try:
                root.mainloop()
            finally:
                if app.clip is not None:
                    app.discard()
    finally:
        camera.release()
        root.destroy()


if __name__ == "__main__":
    main()
