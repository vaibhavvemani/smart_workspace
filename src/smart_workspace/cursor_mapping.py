from dataclasses import dataclass
from math import dist, hypot, isfinite, pi

PALM_ANCHOR_INDICES = (0, 5, 9, 13, 17)
MIN_DT_SECONDS = 1e-3
MAX_DT_SECONDS = 0.25


@dataclass(frozen=True)
class HandPose:
    """Palm anchor position and scale in camera pixel coordinates."""

    x: float
    y: float
    scale: float


def extract_palm_pose(
    landmarks: list[tuple[float, float]] | list[list[float]],
    camera_size: tuple[int, int],
) -> HandPose | None:
    """Compute a pinch-invariant palm center and rotation-resilient palm scale in pixels."""
    width, height = camera_size
    if width < 1 or height < 1 or len(landmarks) < 18:
        return None

    points = [(point[0] * width, point[1] * height) for point in landmarks]
    anchor_x = sum(points[index][0] for index in PALM_ANCHOR_INDICES) / len(PALM_ANCHOR_INDICES)
    anchor_y = sum(points[index][1] for index in PALM_ANCHOR_INDICES) / len(PALM_ANCHOR_INDICES)

    palm_width = dist(points[5], points[17])
    palm_length = dist(points[0], points[9])
    scale = max(palm_width, palm_length)

    if not (isfinite(anchor_x) and isfinite(anchor_y) and isfinite(scale)) or scale <= 1e-6:
        return None
    return HandPose(anchor_x, anchor_y, scale)


def _smoothing_alpha(dt: float, cutoff_hz: float) -> float:
    tau = 1.0 / (2.0 * pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class RelativeCursorMapper:
    """Convert palm motion into distance-invariant relative cursor movement.

    Hand displacement is normalized by palm size so moving a fixed physical distance
    covers the same screen distance regardless of camera depth. A One Euro filter
    suppresses hand jitter while staying responsive during fast sweeps, and a
    pointer-acceleration curve provides fine precision for small targets.
    """

    def __init__(
        self,
        *,
        min_cutoff_hz: float = 1.8,
        beta: float = 2.5,
        d_cutoff_hz: float = 1.0,
        scale_tau_s: float = 0.25,
        jitter_deadzone_palms: float = 0.002,
        max_step_palms: float = 0.8,
        warmup_frames: int = 2,
        base_gain: float = 0.25,
        max_gain: float = 0.65,
        accel_low_speed: float = 0.5,
        accel_high_speed: float = 3.5,
    ) -> None:
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.d_cutoff_hz = d_cutoff_hz
        self.scale_tau_s = scale_tau_s
        self.jitter_deadzone_palms = jitter_deadzone_palms
        self.max_step_palms = max_step_palms
        self.warmup_frames = warmup_frames
        self.base_gain = base_gain
        self.max_gain = max_gain
        self.accel_low_speed = accel_low_speed
        self.accel_high_speed = accel_high_speed

        self._last_timestamp_ms: int | None = None
        self._filtered_x: float | None = None
        self._filtered_y: float | None = None
        self._filtered_scale: float | None = None
        self._dx_palm_hat = 0.0
        self._dy_palm_hat = 0.0
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._warmup_remaining = warmup_frames

    def reset(self) -> None:
        """Clear filter history so the next tracked frame starts without a jump."""
        self._last_timestamp_ms = None
        self._filtered_x = None
        self._filtered_y = None
        self._filtered_scale = None
        self._dx_palm_hat = 0.0
        self._dy_palm_hat = 0.0
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._warmup_remaining = self.warmup_frames

    def update(
        self,
        pose: HandPose,
        timestamp_ms: int,
        screen_size: tuple[int, int],
    ) -> tuple[int, int]:
        """Return the integer screen pixel delta (dx, dy) for this frame."""
        screen_width, screen_height = screen_size
        if screen_width < 1 or screen_height < 1:
            raise ValueError("The screen size must have a positive width and height")

        if (
            self._last_timestamp_ms is None
            or self._filtered_x is None
            or self._filtered_y is None
            or self._filtered_scale is None
        ):
            self._last_timestamp_ms = timestamp_ms
            self._filtered_x = pose.x
            self._filtered_y = pose.y
            self._filtered_scale = pose.scale
            self._dx_palm_hat = 0.0
            self._dy_palm_hat = 0.0
            return 0, 0

        raw_dt = (timestamp_ms - self._last_timestamp_ms) / 1000.0
        if raw_dt <= 0:
            return 0, 0
        if raw_dt > MAX_DT_SECONDS:
            self.reset()
            return self.update(pose, timestamp_ms, screen_size)

        dt = max(raw_dt, MIN_DT_SECONDS)
        self._last_timestamp_ms = timestamp_ms

        if self._warmup_remaining > 0:
            # Let hand position and scale settle as the hand enters the camera frame.
            self._warmup_remaining -= 1
            self._filtered_x = pose.x
            self._filtered_y = pose.y
            self._filtered_scale = pose.scale
            self._dx_palm_hat = 0.0
            self._dy_palm_hat = 0.0
            return 0, 0

        scale_alpha = 1.0 / (1.0 + self.scale_tau_s / dt)
        smoothed_scale = scale_alpha * pose.scale + (1.0 - scale_alpha) * self._filtered_scale
        self._filtered_scale = smoothed_scale

        raw_step_palms = hypot(pose.x - self._filtered_x, pose.y - self._filtered_y) / smoothed_scale
        if raw_step_palms > self.max_step_palms:
            self._filtered_x = pose.x
            self._filtered_y = pose.y
            self._dx_palm_hat = 0.0
            self._dy_palm_hat = 0.0
            return 0, 0

        raw_dx_palm = (pose.x - self._filtered_x) / (smoothed_scale * dt)
        raw_dy_palm = (pose.y - self._filtered_y) / (smoothed_scale * dt)
        d_alpha = _smoothing_alpha(dt, self.d_cutoff_hz)
        self._dx_palm_hat = d_alpha * raw_dx_palm + (1.0 - d_alpha) * self._dx_palm_hat
        self._dy_palm_hat = d_alpha * raw_dy_palm + (1.0 - d_alpha) * self._dy_palm_hat

        speed_estimate = hypot(self._dx_palm_hat, self._dy_palm_hat)
        cutoff = self.min_cutoff_hz + self.beta * speed_estimate
        pos_alpha = _smoothing_alpha(dt, cutoff)

        next_x = pos_alpha * pose.x + (1.0 - pos_alpha) * self._filtered_x
        next_y = pos_alpha * pose.y + (1.0 - pos_alpha) * self._filtered_y
        delta_x_palm = (next_x - self._filtered_x) / smoothed_scale
        delta_y_palm = (next_y - self._filtered_y) / smoothed_scale
        self._filtered_x = next_x
        self._filtered_y = next_y

        step_palms = hypot(delta_x_palm, delta_y_palm)
        if step_palms < self.jitter_deadzone_palms:
            return 0, 0

        speed_palms = step_palms / dt
        gain = self._pointer_gain(speed_palms)
        self._rem_x += delta_x_palm * gain * screen_width
        self._rem_y += delta_y_palm * gain * screen_width

        move_x = round(self._rem_x)
        move_y = round(self._rem_y)
        self._rem_x -= move_x
        self._rem_y -= move_y
        return move_x, move_y

    def _pointer_gain(self, speed_palms: float) -> float:
        span = self.accel_high_speed - self.accel_low_speed
        if span <= 0:
            return self.base_gain
        t = min(max((speed_palms - self.accel_low_speed) / span, 0.0), 1.0)
        smooth_t = t * t * (3.0 - 2.0 * t)
        return self.base_gain + (self.max_gain - self.base_gain) * smooth_t
