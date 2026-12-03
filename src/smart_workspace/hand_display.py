import time

import cv2

from smart_workspace.cursor_practice import draw_cursor_practice
from smart_workspace.desktop_controls import DesktopCursor
from smart_workspace.gestures import detect_pinch
from smart_workspace.hand_tracking import create_landmarker, track_hands, vision


def main() -> None:
    hand_connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open camera 0")

    desktop_cursor = DesktopCursor()
    desktop_cursor_enabled = False
    try:
        with create_landmarker() as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    break

                frame = cv2.flip(frame, 1)
                timestamp_ms = time.monotonic_ns() // 1_000_000
                result = track_hands(landmarker, frame, timestamp_ms)

                frame_height, frame_width = frame.shape[:2]
                preview_scale = min(1.0, 560 / frame_width, 420 / frame_height)
                if preview_scale < 1.0:
                    frame = cv2.resize(
                        frame, (0, 0), fx=preview_scale, fy=preview_scale,
                        interpolation=cv2.INTER_AREA,
                    )

                frame_height, frame_width = frame.shape[:2]
                pinch_results = []
                for hand_landmarks in result.hand_landmarks:
                    points = [
                        (int(landmark.x * frame_width), int(landmark.y * frame_height))
                        for landmark in hand_landmarks
                    ]
                    for connection in hand_connections:
                        cv2.line(
                            frame,
                            points[connection.start],
                            points[connection.end],
                            (0, 255, 0),
                            2,
                        )
                    for point in points:
                        cv2.circle(frame, point, 4, (0, 165, 255), -1)
                    pinch_results.append(detect_pinch(points))

                for hand_number, pinch in enumerate(pinch_results, start=1):
                    if pinch is None:
                        continue
                    is_pinching, ratio = pinch
                    status = "PINCH" if is_pinching else "NO PINCH"
                    label = f"Hand {hand_number}: {status} ({ratio:.2f})"
                    label_y = 28 * hand_number
                    cv2.rectangle(frame, (6, label_y - 21), (250, label_y + 4), (0, 0, 0), -1)
                    cv2.putText(
                        frame,
                        label,
                        (12, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                fingertip = None
                pinch_ratio = None
                if len(result.hand_landmarks) == 1:
                    index_tip = result.hand_landmarks[0][8]
                    fingertip = (index_tip.x, index_tip.y)
                    if pinch_results[0] is not None:
                        _, pinch_ratio = pinch_results[0]
                if desktop_cursor_enabled:
                    desktop_cursor_enabled = desktop_cursor.update(fingertip, pinch_ratio)

                preview = draw_cursor_practice(
                    frame, fingertip, desktop_cursor_enabled, dragging=desktop_cursor.dragging
                )
                cv2.imshow("Hand Landmarker", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    desktop_cursor_enabled = not desktop_cursor_enabled
                    if not desktop_cursor_enabled:
                        desktop_cursor.cancel_drag()
    finally:
        try:
            desktop_cursor.cancel_drag()
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
