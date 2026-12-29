from collections.abc import Sequence
from math import dist, isfinite
from typing import Literal


PINCH_THRESHOLD = 0.30
PINCH_RELEASE_THRESHOLD = 0.40
Signal = Literal["close", "open", "hold"] | None
PoseName = Literal["neutral", "pinch", "two_finger", "open_palm", "closed_fist"]

# Finger landmark tuples: (tip, pip, mcp)
_FINGERS = (
    (8, 6, 5),    # index
    (12, 10, 9),  # middle
    (16, 14, 13), # ring
    (20, 18, 17), # pinky
)


def threshold_signal(ratio: float | None) -> Signal:
    if ratio is None:
        return None
    if ratio < PINCH_THRESHOLD:
        return "close"
    if ratio >= PINCH_RELEASE_THRESHOLD:
        return "open"
    return "hold"


def detect_pinch(points: list[tuple[float, float]]) -> tuple[bool, float] | None:
    """Return whether the hand is pinching and its gap-to-palm-width ratio."""
    thumb_tip, index_tip = points[4], points[8]
    index_knuckle, pinky_knuckle = points[5], points[17]
    palm_width = dist(index_knuckle, pinky_knuckle)
    if palm_width == 0:
        return None

    ratio = dist(thumb_tip, index_tip) / palm_width
    return ratio < PINCH_THRESHOLD, ratio


def _finger_states(
    points: list[tuple[float, float]], palm_scale: float
) -> tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]]:
    """Return (extended, curled, tightly_curled) flags for index, middle, ring, pinky."""
    wrist = points[0]
    extended = []
    curled = []
    tight = []
    for tip_idx, pip_idx, mcp_idx in _FINGERS:
        tip = points[tip_idx]
        pip = points[pip_idx]
        mcp = points[mcp_idx]
        wrist_to_tip = dist(tip, wrist)
        wrist_to_pip = dist(pip, wrist)
        mcp_to_tip = dist(tip, mcp) / palm_scale

        ratio = wrist_to_tip / wrist_to_pip if wrist_to_pip > 1e-6 else 0.0
        is_ext = ratio > 1.15 and mcp_to_tip > 0.55
        is_cur = ratio < 1.02 or mcp_to_tip < 0.48
        is_tight = ratio < 1.05 and mcp_to_tip < 0.45
        extended.append(is_ext)
        curled.append(is_cur)
        tight.append(is_tight)
    return tuple(extended), tuple(curled), tuple(tight)


def classify_hand_pose(
    landmarks: Sequence[Sequence[float]],
    camera_size: tuple[int, int],
    *,
    pinch_signal: Signal = None,
) -> PoseName | None:
    """Classify the static hand pose for multi-gesture control.

    When `pinch_signal` is provided (from the Random Forest or threshold rule),
    an active pinch takes priority over geometric poses.
    """
    width, height = camera_size
    if width < 1 or height < 1 or len(landmarks) < 21:
        return None

    points = [(float(point[0]) * width, float(point[1]) * height) for point in landmarks]
    if not all(isfinite(x) and isfinite(y) for x, y in points):
        return None

    palm_scale = max(dist(points[5], points[17]), dist(points[0], points[9]))
    if palm_scale <= 1e-6:
        return None

    if pinch_signal == "close":
        return "pinch"

    extended, curled, tight = _finger_states(points, palm_scale)
    index_ext, middle_ext, ring_ext, pinky_ext = extended
    index_cur, middle_cur, ring_cur, pinky_cur = curled

    thumb_index_gap = dist(points[4], points[8]) / palm_scale
    thumb_to_index_mcp = dist(points[4], points[5]) / palm_scale
    thumb_to_middle_mcp = dist(points[4], points[9]) / palm_scale
    thumb_to_index_pip = dist(points[4], points[6]) / palm_scale

    # Two-finger scroll pose: index + middle extended, ring + pinky curled, not pinching.
    if (
        index_ext
        and middle_ext
        and ring_cur
        and pinky_cur
        and thumb_index_gap >= 0.40
    ):
        return "two_finger"

    # Closed fist: all four fingers tightly curled into the palm and thumb tucked.
    if (
        all(tight)
        and thumb_to_middle_mcp < 0.75
        and thumb_to_index_pip < 0.58
    ):
        return "closed_fist"

    # Open palm: all four fingers clearly extended and thumb not tucked across palm.
    if (
        index_ext
        and middle_ext
        and ring_ext
        and pinky_ext
        and thumb_to_index_mcp > 0.32
    ):
        return "open_palm"

    return "neutral"
