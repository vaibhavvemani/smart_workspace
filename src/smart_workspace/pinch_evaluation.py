from collections.abc import Callable, Iterable
from statistics import median
from typing import Literal

from smart_workspace.gestures import PINCH_RELEASE_THRESHOLD, PINCH_THRESHOLD
from smart_workspace.pinch_dataset import Clip


Signal = Literal["close", "open", "hold"] | None
RELEASE_TOLERANCE_MS = 250


def rule_signals(clip: Clip) -> Iterable[Signal]:
    for frame in clip.frames:
        ratio = frame.rule_ratio
        if ratio is None:
            yield None
        elif ratio < PINCH_THRESHOLD:
            yield "close"
        elif ratio >= PINCH_RELEASE_THRESHOLD:
            yield "open"
        else:
            yield "hold"


def replay_drag_intervals(
    clip: Clip, signals: Iterable[Signal]
) -> list[tuple[int, int | None]]:
    """Replay the desktop controller's arming and release rules without input events."""
    armed = False
    grab_ms = None
    drags = []
    for frame, signal in zip(clip.frames, signals, strict=True):
        if signal is None or signal == "open":
            if grab_ms is not None:
                drags.append((grab_ms, frame.timestamp_ms))
                grab_ms = None
            armed = signal == "open"
        elif signal == "close" and armed:
            grab_ms = frame.timestamp_ms
            armed = False

    if grab_ms is not None:
        drags.append((grab_ms, None))
    return drags


def evaluate(clips: list[Clip], signals_for: Callable[[Clip], Iterable[Signal]]) -> dict:
    trials = []
    ordinary = []
    for clip in clips:
        drags = replay_drag_intervals(clip, signals_for(clip))
        if clip.mode == "ordinary":
            ordinary.append({
                "clip": clip.name,
                "duration_ms": clip.frames[-1].timestamp_ms,
                "accidental_grabs": len(drags),
            })
            continue

        for start, release in clip.pinch_intervals:
            start_ms = clip.frames[start].timestamp_ms
            release_ms = clip.frames[release].timestamp_ms
            matching = [
                (grab, drop) for grab, drop in drags
                if start_ms - RELEASE_TOLERANCE_MS <= grab < release_ms
            ]
            grab_ms, drop_ms = matching[0] if matching else (None, None)
            trials.append({
                "clip": clip.name,
                "grab_delay_ms": grab_ms - start_ms if grab_ms is not None else None,
                "drop_delay_ms": drop_ms - release_ms if drop_ms is not None else None,
                "regrabs": max(0, len(matching) - 1),
            })

    grabbed = [trial for trial in trials if trial["grab_delay_ms"] is not None]
    ordinary_minutes = sum(item["duration_ms"] for item in ordinary) / 60_000
    accidental_grabs = sum(item["accidental_grabs"] for item in ordinary)
    return {
        "pinch_trials": len(trials),
        "missed_grabs": len(trials) - len(grabbed),
        "median_grab_delay_ms": median(trial["grab_delay_ms"] for trial in grabbed) if grabbed else None,
        "early_drops": sum(
            trial["drop_delay_ms"] is not None and trial["drop_delay_ms"] < -RELEASE_TOLERANCE_MS
            for trial in grabbed
        ),
        "late_or_missing_drops": sum(
            trial["drop_delay_ms"] is None or trial["drop_delay_ms"] > RELEASE_TOLERANCE_MS
            for trial in grabbed
        ),
        "regrabs": sum(trial["regrabs"] for trial in trials),
        "ordinary_minutes": ordinary_minutes,
        "accidental_grabs": accidental_grabs,
        "accidental_grabs_per_minute": accidental_grabs / ordinary_minutes if ordinary_minutes else None,
        "pinch_details": trials,
        "ordinary_details": ordinary,
    }
