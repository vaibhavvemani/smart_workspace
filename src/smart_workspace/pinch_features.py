from math import dist, isfinite


FEATURE_PAIRS = (
    ("thumb_index_gap", 4, 8),
    ("thumb_middle_gap", 4, 12),
    ("thumb_ring_gap", 4, 16),
    ("thumb_pinky_gap", 4, 20),
    ("thumb_extension", 4, 2),
    ("index_extension", 8, 5),
    ("middle_extension", 12, 9),
    ("ring_extension", 16, 13),
    ("pinky_extension", 20, 17),
)
FEATURE_NAMES = tuple(name for name, _, _ in FEATURE_PAIRS)


def pinch_features(
    landmarks: list[list[float]], width: int, height: int
) -> tuple[float, ...] | None:
    """Measure hand shape in the image plane, in units of palm width."""
    points = [(x * width, y * height) for x, y, _ in landmarks]
    palm_width = dist(points[5], points[17])
    if palm_width == 0:
        return None

    features = tuple(dist(points[a], points[b]) / palm_width for _, a, b in FEATURE_PAIRS)
    if all(isfinite(value) for value in features):
        return features
    return None
