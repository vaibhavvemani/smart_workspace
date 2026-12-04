import json
from dataclasses import dataclass
from pathlib import Path

from smart_workspace.gestures import detect_pinch
from smart_workspace.pinch_features import pinch_features


@dataclass(frozen=True)
class Frame:
    timestamp_ms: int
    pinching: bool
    features: tuple[float, ...] | None
    rule_ratio: float | None


@dataclass(frozen=True)
class Clip:
    name: str
    participant: str
    session: str
    mode: str
    label_source: str
    frames: list[Frame]
    pinch_intervals: list[tuple[int, int]]


def load_clips(directory: Path) -> list[Clip]:
    folders = sorted(
        folder for folder in directory.iterdir()
        if folder.is_dir() and folder.name.startswith(("pinch-", "ordinary-"))
    )
    if not folders:
        raise ValueError(f"No saved pinch or ordinary recordings found in {directory}.")

    clips = []
    for folder in folders:
        try:
            clips.append(_load_clip(folder))
        except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
            raise ValueError(f"{folder.name}: {error}") from error
    return clips


def _load_clip(folder: Path) -> Clip:
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    frame_count = metadata["frame_count"]
    mode = metadata["mode"]
    width, height = metadata["width"], metadata["height"]
    if metadata["schema_version"] != 1 or metadata["landmark_fields"] != ["x", "y", "z"]:
        raise ValueError("Unsupported recording format.")
    if frame_count < 1 or min(width, height) < 1 or mode not in {"pinch", "ordinary"}:
        raise ValueError("Invalid frame count, frame dimensions, or clip mode.")

    pinching = []
    intervals = []
    for segment in labels["segments"]:
        name, start, end = segment["label"], segment["start_frame"], segment["end_frame_exclusive"]
        if name not in {"pinch", "no_command"} or start != len(pinching) or not start < end <= frame_count:
            raise ValueError("Invalid label ranges. Labels must cover frames in order without overlaps.")
        is_pinch = name == "pinch"
        pinching.extend([is_pinch] * (end - start))
        if is_pinch:
            if end == frame_count:
                raise ValueError("A pinch interval needs a release frame.")
            intervals.append((start, end))
    expected_intervals = 1 if mode == "pinch" else 0
    if len(pinching) != frame_count or len(intervals) != expected_intervals:
        raise ValueError("Labels do not cover the expected frames and gesture intervals.")

    # Match the integer preview coordinates used by the live threshold detector.
    scale = min(1.0, 560 / width, 420 / height)
    preview_width, preview_height = round(scale * width), round(scale * height)
    frames = []
    last_timestamp = -1
    with (folder / "landmarks.jsonl").open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            row = json.loads(line)
            timestamp = row["timestamp_ms"]
            if index >= frame_count or row["frame"] != index or timestamp <= last_timestamp:
                raise ValueError("Unexpected frame index or timestamp in landmarks.")
            last_timestamp = timestamp
            features = ratio = None
            status = row["tracking_status"]
            if status == "tracked":
                hands = row["hands"]
                if len(hands) != 1 or len(hands[0]) != 21:
                    raise ValueError(f"Expected 21 landmarks for the tracked hand in frame {index}.")
                landmarks = hands[0]
                features = pinch_features(landmarks, width, height)
                if features is not None:
                    points = [(int(x * preview_width), int(y * preview_height)) for x, y, _ in landmarks]
                    measurement = detect_pinch(points)
                    if measurement is not None:
                        _, ratio = measurement
            elif status not in {"missing", "multiple_hands", "invalid_palm"}:
                raise ValueError(f"Unknown tracking status in frame {index}.")
            frames.append(Frame(timestamp, pinching[index], features, ratio))
    if len(frames) != frame_count or frames[0].timestamp_ms != 0 or last_timestamp != metadata["duration_ms"]:
        raise ValueError("Landmark frames or timestamps do not match the metadata.")

    return Clip(
        folder.name, metadata["participant_id"], metadata["session_id"],
        mode, labels["source"], frames, intervals,
    )
