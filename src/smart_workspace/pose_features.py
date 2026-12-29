from collections.abc import Sequence
from math import dist, isfinite

# Distance pairs normalized by rotation-resilient palm scale = max(palm_width, palm_length).
DISTANCE_FEATURE_PAIRS = (
    ("thumb_index_gap", 4, 8),
    ("thumb_middle_gap", 4, 12),
    ("thumb_ring_gap", 4, 16),
    ("thumb_pinky_gap", 4, 20),
    ("thumb_extension", 4, 2),
    ("index_extension", 8, 5),
    ("middle_extension", 12, 9),
    ("ring_extension", 16, 13),
    ("pinky_extension", 20, 17),
    ("index_middle_gap", 8, 12),
    ("middle_ring_gap", 12, 16),
    ("thumb_index_mcp_gap", 4, 5),
    ("thumb_middle_mcp_gap", 4, 9),
)

# Finger curl ratios: dist(tip, wrist) / dist(pip, wrist).
CURL_RATIO_FINGERS = (
    ("index_curl_ratio", 8, 6),
    ("middle_curl_ratio", 12, 10),
    ("ring_curl_ratio", 16, 14),
    ("pinky_curl_ratio", 20, 18),
)

POSE_FEATURE_NAMES = tuple(name for name, _, _ in DISTANCE_FEATURE_PAIRS) + tuple(
    name for name, _, _ in CURL_RATIO_FINGERS
)


def pose_features(
    landmarks: Sequence[Sequence[float]], width: int, height: int
) -> tuple[float, ...] | None:
    """Measure full-hand pose shape in aspect-corrected image space, invariant to distance & yaw."""
    if width < 1 or height < 1 or len(landmarks) < 21:
        return None

    points = [(float(point[0]) * width, float(point[1]) * height) for point in landmarks]
    if not all(isfinite(x) and isfinite(y) for x, y in points):
        return None

    palm_scale = max(dist(points[5], points[17]), dist(points[0], points[9]))
    if palm_scale <= 1e-6:
        return None

    distances = [dist(points[a], points[b]) / palm_scale for _, a, b in DISTANCE_FEATURE_PAIRS]

    wrist = points[0]
    curls: list[float] = []
    for _, tip_idx, pip_idx in CURL_RATIO_FINGERS:
        wrist_to_pip = dist(points[pip_idx], wrist)
        if wrist_to_pip <= 1e-6:
            return None
        curls.append(dist(points[tip_idx], wrist) / wrist_to_pip)

    features = tuple(distances + curls)
    if all(isfinite(value) for value in features):
        return features
    return None
