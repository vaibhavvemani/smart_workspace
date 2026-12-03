import json
import shutil
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import cv2
from cv2.typing import MatLike

from smart_workspace.gestures import PINCH_RELEASE_THRESHOLD, PINCH_THRESHOLD


CONTEXT_MS = 2_000
PINCH_TIMEOUT_MS = 20_000


class PinchTrial:
    """Suggest one pinch interval from consecutive, timestamped observations."""

    def __init__(self) -> None:
        self.start_frame: int | None = None
        self.release_frame: int | None = None
        self.tracking_interrupted = False
        self._release_ms: int | None = None
        self._saw_open_hand = False

    def observe(self, frame: int, elapsed_ms: int, ratio: float | None) -> str | None:
        """Return the next recording cue, or None when review should start."""
        if self._release_ms is not None:
            if elapsed_ms - self._release_ms >= CONTEXT_MS:
                return None
            return "Release captured. Keep your hand open."
        if elapsed_ms >= PINCH_TIMEOUT_MS:
            return None
        if elapsed_ms < CONTEXT_MS:
            return "Get ready. Keep your hand open."

        if self.start_frame is not None:
            if ratio is None:
                self.tracking_interrupted = True
                return "Tracking interrupted. Keep your hand in view."
            if ratio >= PINCH_RELEASE_THRESHOLD:
                self.release_frame = frame
                self._release_ms = elapsed_ms
                return "Release captured. Keep your hand open."
            return "Hold briefly, then release."

        if ratio is None:
            self._saw_open_hand = False
        elif ratio >= PINCH_RELEASE_THRESHOLD:
            self._saw_open_hand = True
        elif self._saw_open_hand and ratio < PINCH_THRESHOLD:
            self.start_frame = frame
            return "Hold briefly, then release."

        if self._saw_open_hand:
            return "Pinch now."
        return "Show one open hand."

    def suggestions(self) -> dict:
        return {
            "start_frame": self.start_frame,
            "release_frame": self.release_frame,
            "tracking_interrupted": self.tracking_interrupted,
        }


def clip_labels(
    frame_count: int,
    start: int | None = None,
    release: int | None = None,
    suggestions: dict | None = None,
) -> dict:
    if frame_count < 1:
        raise ValueError("Record at least one frame before saving.")
    if suggestions is None:
        spans = [("no_command", 0, frame_count)]
        source = "scenario"
    else:
        if start is None or release is None or not 0 <= start < release < frame_count:
            raise ValueError("Mark the pinch start and a later release before saving.")
        spans = [
            ("no_command", 0, start),
            ("pinch", start, release),
            ("no_command", release, frame_count),
        ]
        unchanged = start == suggestions["start_frame"] and release == suggestions["release_frame"]
        source = "threshold_reviewed" if unchanged else "manual"

    labels = {
        "source": source,
        "segments": [
            {"label": label, "start_frame": first, "end_frame_exclusive": last}
            for label, first, last in spans
            if first < last
        ],
    }
    if suggestions is not None:
        labels["suggestions"] = suggestions
    return labels


class Recording:
    def __init__(
        self, output: Path, mode: str, metadata: dict, size: tuple[int, int], fps: float
    ) -> None:
        output.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.draft = Path(mkdtemp(prefix=".draft-", dir=output))
        self.destination = output / f"{mode}-{uuid4().hex[:12]}"
        self.video_path = self.draft / "video.avi"
        self.timestamps_ms: list[int] = []
        self._first_timestamp_ms: int | None = None
        self._size = size
        self._metadata = {
            **metadata,
            "schema_version": 1,
            "mode": mode,
            "width": size[0],
            "height": size[1],
            "mirrored": True,
            "video_fps": fps,
            "landmark_fields": ["x", "y", "z"],
        }
        self._landmarks_file = None
        self._writer = cv2.VideoWriter()
        try:
            codec = cv2.VideoWriter_fourcc(*"MJPG")
            if not self._writer.open(str(self.video_path), codec, fps, size):
                raise RuntimeError("Could not start the video writer.")
            self._landmarks_file = (self.draft / "landmarks.jsonl").open("w", encoding="utf-8")
        except Exception:
            self.discard()
            raise

    def append(
        self, frame: MatLike, timestamp_ms: int, hands: list, tracking_status: str
    ) -> tuple[int, int]:
        if self._landmarks_file is None:
            raise RuntimeError("The clip has already been closed.")
        if frame.shape[:2] != self._size[::-1]:
            raise ValueError("Camera dimensions changed during the recording.")
        if self._first_timestamp_ms is None:
            self._first_timestamp_ms = timestamp_ms

        frame_index = len(self.timestamps_ms)
        elapsed_ms = timestamp_ms - self._first_timestamp_ms
        entry = {
            "frame": frame_index,
            "timestamp_ms": elapsed_ms,
            "tracking_status": tracking_status,
            "hands": [[[point.x, point.y, point.z] for point in hand] for hand in hands],
        }
        if self._writer.write(frame) is False:
            raise RuntimeError("Could not write a video frame.")
        self._landmarks_file.write(json.dumps(entry, allow_nan=False) + "\n")
        self.timestamps_ms.append(elapsed_ms)
        return frame_index, elapsed_ms

    def finish(self) -> None:
        self._writer.release()
        if self._landmarks_file is not None:
            self._landmarks_file.close()
            self._landmarks_file = None

    def save(self, labels: dict) -> Path:
        self.finish()
        metadata = {
            **self._metadata,
            "frame_count": len(self.timestamps_ms),
            "duration_ms": self.timestamps_ms[-1],
        }
        for name, contents in (("metadata.json", metadata), ("labels.json", labels)):
            (self.draft / name).write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
        return self.draft.rename(self.destination)

    def discard(self) -> None:
        self.finish()
        if self.draft.exists():
            shutil.rmtree(self.draft)
