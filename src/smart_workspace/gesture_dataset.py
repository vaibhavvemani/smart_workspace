import json
from dataclasses import dataclass
from pathlib import Path

from smart_workspace.gestures import PoseName, classify_hand_pose, detect_pinch, threshold_signal
from smart_workspace.pose_features import pose_features

GESTURE_MODES = ("pinch", "two_finger", "open_palm", "closed_fist")
RECORDING_MODES = (*GESTURE_MODES, "ordinary")
VALID_LABELS = frozenset((*GESTURE_MODES, "no_command"))


@dataclass(frozen=True)
class GestureFrame:
    timestamp_ms: int
    label: str
    features: tuple[float, ...] | None
    rule_pose: PoseName | None
    rule_ratio: float | None


@dataclass(frozen=True)
class GestureClip:
    name: str
    participant: str
    session: str
    mode: str
    label_source: str
    distance_cm: float | None
    frames: list[GestureFrame]
    intervals: list[tuple[str, int, int]]


def load_gesture_clips(directory: Path) -> list[GestureClip]:
    prefixes = tuple(f"{mode}-" for mode in RECORDING_MODES)
    folders = sorted(
        folder for folder in directory.iterdir()
        if folder.is_dir() and folder.name.startswith(prefixes)
    )
    if not folders:
        raise ValueError(f"No saved gesture recordings found in {directory}.")

    clips = []
    for folder in folders:
        try:
            clips.append(_load_gesture_clip(folder))
        except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
            raise ValueError(f"{folder.name}: {error}") from error
    return clips


def _load_gesture_clip(folder: Path) -> GestureClip:
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    frame_count = metadata["frame_count"]
    mode = metadata["mode"]
    width, height = metadata["width"], metadata["height"]
    if metadata["schema_version"] != 1 or metadata["landmark_fields"] != ["x", "y", "z"]:
        raise ValueError("Unsupported recording format.")
    if frame_count < 1 or min(width, height) < 1 or mode not in RECORDING_MODES:
        raise ValueError("Invalid frame count, frame dimensions, or clip mode.")

    frame_labels: list[str] = []
    intervals: list[tuple[str, int, int]] = []
    for segment in labels["segments"]:
        name = segment["label"]
        start = segment["start_frame"]
        end = segment["end_frame_exclusive"]
        if name not in VALID_LABELS or start != len(frame_labels) or not start < end <= frame_count:
            raise ValueError("Invalid label ranges. Labels must cover frames in order without overlaps.")
        frame_labels.extend([name] * (end - start))
        if name != "no_command":
            if end == frame_count:
                raise ValueError(f"A {name} interval needs a release frame.")
            intervals.append((name, start, end))

    expected_intervals = 0 if mode == "ordinary" else 1
    if len(frame_labels) != frame_count or len(intervals) != expected_intervals:
        raise ValueError("Labels do not cover the expected frames and gesture intervals.")

    scale = min(1.0, 560 / width, 420 / height)
    preview_width, preview_height = round(scale * width), round(scale * height)
    frames: list[GestureFrame] = []
    last_timestamp = -1
    with (folder / "landmarks.jsonl").open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            row = json.loads(line)
            timestamp = row["timestamp_ms"]
            if index >= frame_count or row["frame"] != index or timestamp <= last_timestamp:
                raise ValueError("Unexpected frame index or timestamp in landmarks.")
            last_timestamp = timestamp
            features = None
            rule_pose: PoseName | None = None
            ratio: float | None = None
            status = row["tracking_status"]
            if status == "tracked":
                hands = row["hands"]
                if len(hands) != 1 or len(hands[0]) != 21:
                    raise ValueError(f"Expected 21 landmarks for the tracked hand in frame {index}.")
                landmarks = hands[0]
                features = pose_features(landmarks, width, height)
                if features is not None:
                    points = [(int(x * preview_width), int(y * preview_height)) for x, y, _ in landmarks]
                    measurement = detect_pinch(points)
                    if measurement is not None:
                        _, ratio = measurement
                    rule_pose = classify_hand_pose(
                        landmarks, (width, height), pinch_signal=threshold_signal(ratio)
                    )
            elif status not in {"missing", "multiple_hands", "invalid_palm"}:
                raise ValueError(f"Unknown tracking status in frame {index}.")
            frames.append(GestureFrame(timestamp, frame_labels[index], features, rule_pose, ratio))

    if len(frames) != frame_count or frames[0].timestamp_ms != 0 or last_timestamp != metadata["duration_ms"]:
        raise ValueError("Landmark frames or timestamps do not match the metadata.")

    raw_distance = metadata.get("approx_hand_distance_cm")
    distance_cm = float(raw_distance) if raw_distance is not None else None
    return GestureClip(
        folder.name,
        metadata["participant_id"],
        metadata["session_id"],
        mode,
        labels["source"],
        distance_cm,
        frames,
        intervals,
    )
