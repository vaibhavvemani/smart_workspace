import unittest
from types import SimpleNamespace
from unittest.mock import patch

from smart_workspace.cursor_mapping import HandPose, RelativeCursorMapper, extract_palm_pose
from smart_workspace.desktop_controls import DesktopCursor
from smart_workspace.hand_display import select_active_hand


def make_hand_landmarks(
    cx: float = 0.5,
    cy: float = 0.5,
    scale: float = 0.1,
    *,
    index_tip_offset: tuple[float, float] = (-0.02, -0.18),
    thumb_tip_offset: tuple[float, float] = (-0.08, -0.05),
    yaw_width_factor: float = 1.0,
) -> list[tuple[float, float]]:
    """Build 21 synthetic normalized landmarks centered around (cx, cy)."""
    points = [(cx, cy)] * 21
    points[0] = (cx, cy + scale * 0.6)  # wrist
    points[5] = (cx - scale * 0.5 * yaw_width_factor, cy - scale * 0.2)  # index MCP
    points[9] = (cx, cy - scale * 0.4)  # middle MCP (palm_length = 1.0 * scale)
    points[13] = (cx + scale * 0.25 * yaw_width_factor, cy - scale * 0.25)  # ring MCP
    points[17] = (cx + scale * 0.5 * yaw_width_factor, cy - scale * 0.2)  # pinky MCP
    points[4] = (cx + thumb_tip_offset[0], cy + thumb_tip_offset[1])
    points[8] = (cx + index_tip_offset[0], cy + index_tip_offset[1])
    return points


class PalmPoseTests(unittest.TestCase):
    def test_pinch_finger_curl_does_not_move_palm_anchor(self) -> None:
        open_hand = make_hand_landmarks(index_tip_offset=(-0.02, -0.20), thumb_tip_offset=(-0.09, -0.04))
        pinched_hand = make_hand_landmarks(index_tip_offset=(-0.04, -0.09), thumb_tip_offset=(-0.04, -0.09))

        open_pose = extract_palm_pose(open_hand, (1280, 720))
        pinched_pose = extract_palm_pose(pinched_hand, (1280, 720))

        self.assertIsNotNone(open_pose)
        self.assertIsNotNone(pinched_pose)
        self.assertAlmostEqual(open_pose.x, pinched_pose.x)
        self.assertAlmostEqual(open_pose.y, pinched_pose.y)
        self.assertAlmostEqual(open_pose.scale, pinched_pose.scale)

    def test_yaw_foreshortening_keeps_palm_scale_stable(self) -> None:
        frontal = make_hand_landmarks(scale=0.1, yaw_width_factor=1.0)
        yawed = make_hand_landmarks(scale=0.1, yaw_width_factor=0.25)

        frontal_pose = extract_palm_pose(frontal, (1000, 1000))
        yawed_pose = extract_palm_pose(yawed, (1000, 1000))

        self.assertIsNotNone(frontal_pose)
        self.assertIsNotNone(yawed_pose)
        self.assertAlmostEqual(frontal_pose.scale, yawed_pose.scale)


class RelativeCursorMapperTests(unittest.TestCase):
    def _simulate_sweep(self, *, scale_px: float, palm_widths: float, steps: int = 20, dt_ms: int = 33) -> int:
        mapper = RelativeCursorMapper(warmup_frames=0)
        total_dx = 0
        for step in range(steps + 1):
            x = 200.0 + (step / steps) * palm_widths * scale_px
            dx, _ = mapper.update(HandPose(x=x, y=300.0, scale=scale_px), step * dt_ms, (1440, 900))
            total_dx += dx
        return total_dx

    def test_distance_invariance(self) -> None:
        near_dx = self._simulate_sweep(scale_px=160.0, palm_widths=1.5)
        far_dx = self._simulate_sweep(scale_px=80.0, palm_widths=1.5)
        very_far_dx = self._simulate_sweep(scale_px=40.0, palm_widths=1.5)

        self.assertGreater(near_dx, 300)
        self.assertEqual(near_dx, far_dx)
        self.assertEqual(near_dx, very_far_dx)

    def test_pointer_acceleration_increases_distance_for_fast_sweeps(self) -> None:
        slow_dx = self._simulate_sweep(scale_px=100.0, palm_widths=1.0, steps=60, dt_ms=50)
        fast_dx = self._simulate_sweep(scale_px=100.0, palm_widths=1.0, steps=10, dt_ms=25)
        self.assertGreater(fast_dx, slow_dx * 1.4)

    def test_subpixel_accumulation_moves_during_slow_drift(self) -> None:
        mapper = RelativeCursorMapper(jitter_deadzone_palms=0.0, warmup_frames=0)
        total_dx = 0
        for step in range(40):
            # 0.0025 palm-widths per frame -> < 1.5 px raw, should still accumulate cleanly.
            pose = HandPose(x=300.0 + step * 0.25, y=300.0, scale=100.0)
            dx, _ = mapper.update(pose, step * 33, (1440, 900))
            total_dx += dx
        self.assertGreater(total_dx, 15)

    def test_reset_clutches_and_warms_up_without_entry_jump(self) -> None:
        mapper = RelativeCursorMapper(warmup_frames=2)
        mapper.update(HandPose(x=100.0, y=100.0, scale=100.0), 0, (1440, 900))
        mapper.reset()
        # Partial hand entering the frame with rapid settling should emit zero movement.
        self.assertEqual(mapper.update(HandPose(x=900.0, y=900.0, scale=60.0), 33, (1440, 900)), (0, 0))
        self.assertEqual(mapper.update(HandPose(x=980.0, y=820.0, scale=110.0), 66, (1440, 900)), (0, 0))
        self.assertEqual(mapper.update(HandPose(x=990.0, y=800.0, scale=120.0), 99, (1440, 900)), (0, 0))
        # Once settled, normal movement begins smoothly.
        dx, _ = mapper.update(HandPose(x=1010.0, y=800.0, scale=120.0), 132, (1440, 900))
        self.assertGreater(dx, 0)


class FakePyAutoGUI:
    LEFT = "left"

    class FailSafeException(Exception):
        pass

    def __init__(self, width: int = 1440, height: int = 900, start: tuple[int, int] = (720, 450)) -> None:
        self.width = width
        self.height = height
        self.pos = list(start)
        self.events: list[tuple] = []

    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def position(self) -> tuple[int, int]:
        return self.pos[0], self.pos[1]

    def moveTo(self, x: int, y: int, _pause: bool = False) -> None:
        self.pos = [x, y]
        self.events.append(("move", x, y))

    def dragTo(self, x: int, y: int, button: str = LEFT, mouseDownUp: bool = False, _pause: bool = False) -> None:
        self.pos = [x, y]
        self.events.append(("drag", x, y))

    def mouseDown(self, button: str = LEFT, _pause: bool = False) -> None:
        self.events.append(("down", self.pos[0], self.pos[1]))

    def mouseUp(self, button: str = LEFT, _pause: bool = False) -> None:
        self.events.append(("up", self.pos[0], self.pos[1]))


class FakeWindowDragger:
    def __init__(self, *, acquirable: bool = True) -> None:
        self.acquirable = acquirable
        self.active = False
        self.moves: list[tuple[float, float]] = []
        self.begin_calls = 0
        self.end_calls = 0

    def begin(self, cursor_x: float, cursor_y: float) -> bool:
        self.begin_calls += 1
        if not self.acquirable:
            return False
        self.active = True
        return True

    def move_by(self, dx: float, dy: float) -> bool:
        if not self.active:
            return False
        self.moves.append((dx, dy))
        return True

    def end(self) -> None:
        if self.active:
            self.end_calls += 1
        self.active = False


class DesktopCursorTests(unittest.TestCase):
    def test_quick_pinch_with_small_drift_is_clean_click(self) -> None:
        fake = FakePyAutoGUI()
        dragger = FakeWindowDragger(acquirable=True)
        cursor = DesktopCursor(
            window_dragger=dragger, release_debounce_ms=60, click_deadzone_px=10.0
        )
        with patch("smart_workspace.desktop_controls.pag", fake):
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "open", 0)
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "close", 33)
            # Tiny 1px palm shift during pinch stays inside click deadzone.
            cursor.update_signal(HandPose(501.0, 300.5, 100.0), "close", 66)
            cursor.update_signal(HandPose(501.0, 300.5, 100.0), "open", 100)
            cursor.update_signal(HandPose(501.0, 300.5, 100.0), "open", 170)

        self.assertFalse(cursor.dragging)
        self.assertEqual(dragger.begin_calls, 0)
        event_types = [event[0] for event in fake.events]
        self.assertEqual(event_types, ["down", "up"])
        self.assertEqual(fake.events[0][1:], fake.events[1][1:])

    def test_pinch_and_pull_drags_window_without_clicking_contents(self) -> None:
        fake = FakePyAutoGUI()
        dragger = FakeWindowDragger(acquirable=True)
        cursor = DesktopCursor(
            mapper=RelativeCursorMapper(warmup_frames=0),
            window_dragger=dragger,
            release_debounce_ms=60,
            click_deadzone_px=10.0,
        )
        with patch("smart_workspace.desktop_controls.pag", fake):
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "open", 0)
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "close", 33)
            # Pull right past the 10px click deadzone to acquire and move the window.
            cursor.update_signal(HandPose(525.0, 300.0, 100.0), "close", 66)
            cursor.update_signal(HandPose(550.0, 310.0, 100.0), "close", 99)
            self.assertTrue(dragger.active)
            # Release cleanly without emitting a stray mouse click inside the window.
            cursor.update_signal(HandPose(550.0, 310.0, 100.0), "open", 132)
            cursor.update_signal(HandPose(550.0, 310.0, 100.0), "open", 200)

        self.assertFalse(cursor.dragging)
        self.assertEqual(dragger.begin_calls, 1)
        self.assertEqual(dragger.end_calls, 1)
        self.assertGreater(sum(dx for dx, _ in dragger.moves), 30)
        # No mouseDown/mouseUp sent to app contents during window drag.
        self.assertNotIn("down", [e[0] for e in fake.events])
        self.assertNotIn("up", [e[0] for e in fake.events])

    def test_brief_open_flicker_does_not_drop_drag(self) -> None:
        fake = FakePyAutoGUI()
        dragger = FakeWindowDragger(acquirable=False)
        cursor = DesktopCursor(
            mapper=RelativeCursorMapper(warmup_frames=0),
            window_dragger=dragger,
            release_debounce_ms=60,
            click_deadzone_px=5.0,
        )
        with patch("smart_workspace.desktop_controls.pag", fake):
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "open", 0)
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "close", 33)
            cursor.update_signal(HandPose(515.0, 300.0, 100.0), "close", 50)
            # Brief 33ms flicker to "open", then back to "close"
            cursor.update_signal(HandPose(520.0, 300.0, 100.0), "open", 66)
            self.assertTrue(cursor.dragging)
            cursor.update_signal(HandPose(535.0, 300.0, 100.0), "close", 99)
            self.assertTrue(cursor.dragging)
            # Sustained open releases after debounce
            cursor.update_signal(HandPose(535.0, 300.0, 100.0), "open", 132)
            self.assertTrue(cursor.dragging)
            cursor.update_signal(HandPose(535.0, 300.0, 100.0), "open", 200)
            self.assertFalse(cursor.dragging)

        self.assertEqual([event[0] for event in fake.events].count("up"), 1)

    def test_tracking_grace_period_holds_brief_dropout_and_releases_prolonged_loss(self) -> None:
        fake = FakePyAutoGUI()
        dragger = FakeWindowDragger(acquirable=True)
        cursor = DesktopCursor(
            window_dragger=dragger, tracking_grace_ms=180, click_deadzone_px=0.0
        )
        with patch("smart_workspace.desktop_controls.pag", fake):
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "open", 0)
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "close", 33)
            self.assertTrue(dragger.active)
            # Brief 100ms dropout: drag must survive and not jump on return.
            cursor.update_signal(None, None, 66)
            cursor.update_signal(None, None, 130)
            self.assertTrue(cursor.dragging)
            self.assertTrue(dragger.active)
            pos_before_recovery = tuple(fake.pos)
            cursor.update_signal(HandPose(650.0, 400.0, 100.0), "close", 166)
            self.assertTrue(cursor.dragging)
            self.assertEqual(tuple(fake.pos), pos_before_recovery)

            # Prolonged loss >= 180ms safely drops the window drag.
            cursor.update_signal(None, None, 200)
            cursor.update_signal(None, None, 400)
            self.assertFalse(cursor.dragging)
            self.assertFalse(dragger.active)


class ActiveHandSelectionTests(unittest.TestCase):
    def test_keeps_lock_on_active_hand_when_second_hand_enters(self) -> None:
        right_hand = [SimpleNamespace(x=x, y=y) for x, y in make_hand_landmarks(cx=0.7, cy=0.5)]
        left_hand = [SimpleNamespace(x=x, y=y) for x, y in make_hand_landmarks(cx=0.2, cy=0.5)]

        first_hand, first_pose = select_active_hand([right_hand], (1000, 1000), None)
        self.assertIs(first_hand, right_hand)
        self.assertIsNotNone(first_pose)

        selected, pose = select_active_hand([left_hand, right_hand], (1000, 1000), first_pose)
        self.assertIs(selected, right_hand)
        self.assertIsNotNone(pose)

        # Without a prior lock, two hands remain ambiguous.
        ambiguous_hand, ambiguous_pose = select_active_hand([left_hand, right_hand], (1000, 1000), None)
        self.assertIsNone(ambiguous_hand)
        self.assertIsNone(ambiguous_pose)


if __name__ == "__main__":
    unittest.main()
