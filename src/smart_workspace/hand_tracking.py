from pathlib import Path

import cv2
import mediapipe as mp
from cv2.typing import MatLike


vision = mp.tasks.vision


def create_landmarker() -> vision.HandLandmarker:
    model_path = Path(__file__).resolve().with_name("hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def track_hands(
    landmarker: vision.HandLandmarker, frame: MatLike, timestamp_ms: int
) -> vision.HandLandmarkerResult:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return landmarker.detect_for_video(image, timestamp_ms)
