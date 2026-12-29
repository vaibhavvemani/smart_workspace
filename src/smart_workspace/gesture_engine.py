from collections import deque
from dataclasses import dataclass
from math import hypot
from typing import Literal

from smart_workspace.cursor_mapping import HandPose
from smart_workspace.gestures import PoseName

SwipeDirection = Literal["left", "right"]


@dataclass(frozen=True)
class GestureAction:
    """Desktop actions and UI status emitted for a single camera frame."""

    scroll_clicks: int = 0
    switch_space: SwipeDirection | None = None
    minimize: bool = False
    suppress_cursor: bool = False
    active_gesture: str | None = None
    fist_progress: float = 0.0


@dataclass(frozen=True)
class _PalmSample:
    timestamp_ms: int
    x: float
    y: float
    scale: float


class GestureEngine:
    """Temporal gesture recognizer layered on top of per-frame hand poses.

    Converts static pose predictions + palm motion into:
    - Continuous vertical scrolling while holding `two_finger`
    - Discrete horizontal macOS Space switching on fast, straight `open_palm` flicks
    - Dwell-guarded window minimize on sustained `closed_fist`
    """

    def __init__(
        self,
        *,
        scroll_enter_ms: int = 120,
        scroll_exit_ms: int = 80,
        scroll_sensitivity: float = 32.0,
        scroll_deadzone_palms: float = 0.008,
        natural_scroll: bool = True,
        swipe_window_ms: int = 420,
        swipe_min_dt_ms: int = 60,
        swipe_min_distance_palms: float = 1.20,
        swipe_min_speed_palms: float = 3.6,
        swipe_horizontal_ratio: float = 1.9,
        swipe_min_straightness: float = 0.80,
        swipe_blur_grace_ms: int = 120,
        swipe_cooldown_ms: int = 750,
        fist_dwell_ms: int = 500,
        fist_break_grace_ms: int = 80,
        fist_max_speed_palms: float = 1.4,
        fist_cooldown_ms: int = 1200,
        fist_arm_window_ms: int = 1500,
        post_drag_guard_ms: int = 250,
    ) -> None:
        self.scroll_enter_ms = scroll_enter_ms
        self.scroll_exit_ms = scroll_exit_ms
        self.scroll_sensitivity = scroll_sensitivity
        self.scroll_deadzone_palms = scroll_deadzone_palms
        self.natural_scroll = natural_scroll

        self.swipe_window_ms = swipe_window_ms
        self.swipe_min_dt_ms = swipe_min_dt_ms
        self.swipe_min_distance_palms = swipe_min_distance_palms
        self.swipe_min_speed_palms = swipe_min_speed_palms
        self.swipe_horizontal_ratio = swipe_horizontal_ratio
        self.swipe_min_straightness = swipe_min_straightness
        self.swipe_blur_grace_ms = swipe_blur_grace_ms
        self.swipe_cooldown_ms = swipe_cooldown_ms

        self.fist_dwell_ms = fist_dwell_ms
        self.fist_break_grace_ms = fist_break_grace_ms
        self.fist_max_speed_palms = fist_max_speed_palms
        self.fist_cooldown_ms = fist_cooldown_ms
        self.fist_arm_window_ms = fist_arm_window_ms
        self.post_drag_guard_ms = post_drag_guard_ms

        self._scroll_since_ms: int | None = None
        self._scroll_lost_ms: int | None = None
        self._scrolling = False
        self._scroll_last_y: float | None = None
        self._scroll_rem = 0.0

        self._swipe_buffer: deque[_PalmSample] = deque()
        self._swipe_last_open_ms: int | None = None
        self._swipe_cooldown_until_ms = 0
        self._last_swipe_label: str | None = None
        self._last_swipe_banner_until_ms = 0

        self._fist_armed_until_ms: int | None = None
        self._fist_since_ms: int | None = None
        self._fist_lost_ms: int | None = None
        self._fist_last_sample: _PalmSample | None = None
        self._fist_cooldown_until_ms = 0
        self._fist_needs_release = False
        self._fist_banner_until_ms = 0

        self._was_dragging = False
        self._drag_guard_until_ms = 0

    def reset(self) -> None:
        """Clear all gesture buffers, dwell timers, and scroll accumulators."""
        self._reset_scroll()
        self._swipe_buffer.clear()
        self._swipe_last_open_ms = None
        self._fist_armed_until_ms = None
        self._reset_fist(keep_release_lock=False)
        self._was_dragging = False

    def _reset_scroll(self) -> None:
        self._scroll_since_ms = None
        self._scroll_lost_ms = None
        self._scrolling = False
        self._scroll_last_y = None
        self._scroll_rem = 0.0

    def _reset_fist(self, *, keep_release_lock: bool) -> None:
        self._fist_since_ms = None
        self._fist_lost_ms = None
        self._fist_last_sample = None
        if not keep_release_lock:
            self._fist_needs_release = False

    def update(
        self,
        pose: HandPose | None,
        pose_name: PoseName | None,
        timestamp_ms: int,
        *,
        dragging: bool = False,
    ) -> GestureAction:
        """Process one camera frame and return any triggered secondary gesture actions."""
        if dragging:
            self._was_dragging = True
            self._reset_scroll()
            self._swipe_buffer.clear()
            self._reset_fist(keep_release_lock=False)
            return GestureAction()

        if self._was_dragging:
            self._was_dragging = False
            self._drag_guard_until_ms = timestamp_ms + self.post_drag_guard_ms

        if pose is None or pose_name is None or pose_name == "pinch":
            self._reset_scroll()
            self._swipe_buffer.clear()
            if pose is None or pose_name is None:
                self._fist_armed_until_ms = None
            self._reset_fist(keep_release_lock=False)
            return GestureAction()

        if timestamp_ms < self._drag_guard_until_ms:
            self._reset_scroll()
            self._swipe_buffer.clear()
            self._reset_fist(keep_release_lock=False)
            return GestureAction()

        if pose_name == "open_palm":
            self._fist_armed_until_ms = timestamp_ms + self.fist_arm_window_ms

        # 1. Two-finger continuous scroll
        scroll_action = self._update_scroll(pose, pose_name, timestamp_ms)
        if scroll_action is not None:
            self._swipe_buffer.clear()
            self._reset_fist(keep_release_lock=False)
            return scroll_action

        # 2. Closed fist dwell-to-minimize
        fist_action = self._update_fist(pose, pose_name, timestamp_ms)
        if fist_action is not None:
            self._swipe_buffer.clear()
            return fist_action

        # 3. Open-palm fast horizontal swipe
        swipe_action = self._update_swipe(pose, pose_name, timestamp_ms)
        if swipe_action is not None:
            return swipe_action

        # Keep brief visual status banners alive right after discrete triggers.
        if timestamp_ms < self._fist_banner_until_ms:
            return GestureAction(active_gesture="Window minimized")
        if timestamp_ms < self._last_swipe_banner_until_ms and self._last_swipe_label:
            return GestureAction(active_gesture=self._last_swipe_label)
        return GestureAction()

    def _update_scroll(
        self, pose: HandPose, pose_name: PoseName, timestamp_ms: int
    ) -> GestureAction | None:
        if pose_name == "two_finger":
            self._scroll_lost_ms = None
            if self._scroll_since_ms is None:
                self._scroll_since_ms = timestamp_ms
            if not self._scrolling:
                if timestamp_ms - self._scroll_since_ms < self.scroll_enter_ms:
                    return None
                self._scrolling = True
                self._scroll_last_y = pose.y
                self._scroll_rem = 0.0
                return GestureAction(suppress_cursor=True, active_gesture="Two-finger scroll")

            assert self._scroll_last_y is not None
            dy_palms = (pose.y - self._scroll_last_y) / pose.scale
            self._scroll_last_y = pose.y
            clicks = 0
            if abs(dy_palms) >= self.scroll_deadzone_palms:
                # Moving fingers up (dy < 0) scrolls content up / page down in natural mode.
                direction = 1.0 if self.natural_scroll else -1.0
                self._scroll_rem += dy_palms * direction * self.scroll_sensitivity
                clicks = round(self._scroll_rem)
                self._scroll_rem -= clicks
            return GestureAction(
                scroll_clicks=clicks,
                suppress_cursor=True,
                active_gesture="Two-finger scroll",
            )

        if self._scrolling:
            if self._scroll_lost_ms is None:
                self._scroll_lost_ms = timestamp_ms
            if timestamp_ms - self._scroll_lost_ms < self.scroll_exit_ms:
                return GestureAction(suppress_cursor=True, active_gesture="Two-finger scroll")
            self._reset_scroll()
        else:
            self._scroll_since_ms = None
        return None

    def _update_fist(
        self, pose: HandPose, pose_name: PoseName, timestamp_ms: int
    ) -> GestureAction | None:
        if pose_name != "closed_fist":
            if self._fist_since_ms is not None:
                if self._fist_lost_ms is None:
                    self._fist_lost_ms = timestamp_ms
                if timestamp_ms - self._fist_lost_ms < self.fist_break_grace_ms:
                    progress = min(1.0, (timestamp_ms - self._fist_since_ms) / max(self.fist_dwell_ms, 1))
                    return GestureAction(
                        suppress_cursor=True,
                        active_gesture="Hold fist to minimize",
                        fist_progress=progress,
                    )
            self._reset_fist(keep_release_lock=False)
            return None

        if self._fist_needs_release:
            return GestureAction(
                suppress_cursor=True,
                active_gesture="Window minimized" if timestamp_ms < self._fist_banner_until_ms else "Release fist",
                fist_progress=0.0,
            )

        if (
            self._fist_since_ms is None
            and (self._fist_armed_until_ms is None or timestamp_ms > self._fist_armed_until_ms)
        ):
            # Require transitioning from an open hand so resting curled hands never minimize.
            return None

        if timestamp_ms < self._fist_cooldown_until_ms:
            return GestureAction(suppress_cursor=True, active_gesture="Fist cooldown")

        self._fist_lost_ms = None
        sample = _PalmSample(timestamp_ms, pose.x, pose.y, pose.scale)
        if self._fist_last_sample is not None:
            dt_s = (timestamp_ms - self._fist_last_sample.timestamp_ms) / 1000.0
            if dt_s > 0:
                avg_scale = 0.5 * (pose.scale + self._fist_last_sample.scale)
                speed = hypot(pose.x - self._fist_last_sample.x, pose.y - self._fist_last_sample.y) / (avg_scale * dt_s)
                if speed > self.fist_max_speed_palms:
                    # Hand is moving briskly (e.g. repositioning or lowering); restart dwell.
                    self._fist_since_ms = timestamp_ms
        self._fist_last_sample = sample

        if self._fist_since_ms is None:
            self._fist_since_ms = timestamp_ms

        elapsed = timestamp_ms - self._fist_since_ms
        progress = min(1.0, elapsed / max(self.fist_dwell_ms, 1))
        if elapsed >= self.fist_dwell_ms:
            self._fist_cooldown_until_ms = timestamp_ms + self.fist_cooldown_ms
            self._fist_banner_until_ms = timestamp_ms + 700
            self._reset_fist(keep_release_lock=True)
            self._fist_needs_release = True
            return GestureAction(
                minimize=True,
                suppress_cursor=True,
                active_gesture="Window minimized",
                fist_progress=1.0,
            )

        return GestureAction(
            suppress_cursor=True,
            active_gesture="Hold fist to minimize",
            fist_progress=progress,
        )

    def _update_swipe(
        self, pose: HandPose, pose_name: PoseName, timestamp_ms: int
    ) -> GestureAction | None:
        if timestamp_ms < self._swipe_cooldown_until_ms:
            self._swipe_buffer.clear()
            self._swipe_last_open_ms = None
            return None

        if pose_name == "open_palm":
            self._swipe_last_open_ms = timestamp_ms
        elif (
            pose_name == "neutral"
            and self._swipe_buffer
            and self._swipe_last_open_ms is not None
            and timestamp_ms - self._swipe_last_open_ms <= self.swipe_blur_grace_ms
        ):
            # Tolerate brief motion-blur frames mid-flick without dropping the stroke.
            pass
        else:
            self._swipe_buffer.clear()
            self._swipe_last_open_ms = None
            return None

        sample = _PalmSample(timestamp_ms, pose.x, pose.y, pose.scale)
        self._swipe_buffer.append(sample)
        cutoff = timestamp_ms - self.swipe_window_ms
        while self._swipe_buffer and self._swipe_buffer[0].timestamp_ms < cutoff:
            self._swipe_buffer.popleft()

        if len(self._swipe_buffer) < 2:
            return None

        samples = list(self._swipe_buffer)
        latest = samples[-1]
        # Scan backward for a fast, straight horizontal stroke inside the rolling window.
        path_px = 0.0
        for idx in range(len(samples) - 2, -1, -1):
            curr = samples[idx]
            nxt = samples[idx + 1]
            path_px += hypot(nxt.x - curr.x, nxt.y - curr.y)
            dt_ms = latest.timestamp_ms - curr.timestamp_ms
            if dt_ms < self.swipe_min_dt_ms:
                continue

            avg_scale = 0.5 * (curr.scale + latest.scale)
            dx_px = latest.x - curr.x
            dy_px = latest.y - curr.y
            net_px = hypot(dx_px, dy_px)
            if path_px <= 1e-6 or avg_scale <= 1e-6:
                continue

            dx_palms = dx_px / avg_scale
            dy_palms = dy_px / avg_scale
            speed_palms = abs(dx_palms) / (dt_ms / 1000.0)
            straightness = net_px / path_px

            if (
                abs(dx_palms) >= self.swipe_min_distance_palms
                and speed_palms >= self.swipe_min_speed_palms
                and abs(dx_palms) >= self.swipe_horizontal_ratio * max(abs(dy_palms), 1e-6)
                and straightness >= self.swipe_min_straightness
            ):
                # Flicking hand left (dx < 0) pulls the next desktop from the right (Ctrl+Right).
                space_dir: SwipeDirection = "right" if dx_palms < 0 else "left"
                label = "Next desktop" if space_dir == "right" else "Previous desktop"
                self._swipe_buffer.clear()
                self._swipe_last_open_ms = None
                self._swipe_cooldown_until_ms = timestamp_ms + self.swipe_cooldown_ms
                self._last_swipe_label = label
                self._last_swipe_banner_until_ms = timestamp_ms + 700
                return GestureAction(
                    switch_space=space_dir,
                    suppress_cursor=True,
                    active_gesture=label,
                )

        return None
