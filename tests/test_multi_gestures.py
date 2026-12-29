import unittest
from unittest.mock import patch

from smart_workspace.cursor_mapping import HandPose
from smart_workspace.desktop_controls import DesktopCursor
from smart_workspace.gesture_engine import GestureEngine
from smart_workspace.gestures import classify_hand_pose


def build_pose_landmarks(
    *,
    extended: tuple[bool, bool, bool, bool],
    thumb_tucked: bool = False,
    cx: float = 0.5,
    cy: float = 0.5,
    scale: float = 0.12,
) -> list[tuple[float, float]]:
    """Build 21 synthetic normalized hand landmarks with chosen finger extension states."""
    pts = [(cx, cy)] * 21
    # Wrist and MCP knuckles
    pts[0] = (cx, cy + scale * 0.65)
    pts[5] = (cx - scale * 0.45, cy - scale * 0.15)
    pts[9] = (cx - scale * 0.10, cy - scale * 0.35)
    pts[13] = (cx + scale * 0.20, cy - scale * 0.25)
    pts[17] = (cx + scale * 0.45, cy - scale * 0.10)

    # Thumb landmarks
    pts[1] = (cx - scale * 0.35, cy + scale * 0.35)
    pts[2] = (cx - scale * 0.55, cy + scale * 0.10)
    pts[3] = (cx - scale * 0.68, cy - scale * 0.05)
    if thumb_tucked:
        pts[4] = (cx - scale * 0.18, cy - scale * 0.22)
    else:
        pts[4] = (cx - scale * 0.90, cy - scale * 0.15)

    # Four fingers: (mcp, pip, dip, tip)
    fingers = (
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    )
    for is_ext, (mcp_i, pip_i, dip_i, tip_i) in zip(extended, fingers, strict=True):
        mx, my = pts[mcp_i]
        if is_ext:
            pts[pip_i] = (mx, my - scale * 0.45)
            pts[dip_i] = (mx, my - scale * 0.72)
            pts[tip_i] = (mx, my - scale * 0.98)
        else:
            pts[pip_i] = (mx, my - scale * 0.18)
            pts[dip_i] = (mx, my + scale * 0.05)
            pts[tip_i] = (mx, my + scale * 0.20)
    return pts


class PoseClassificationTests(unittest.TestCase):
    def test_classifies_open_palm_two_finger_closed_fist_and_pinch(self) -> None:
        open_lm = build_pose_landmarks(extended=(True, True, True, True))
        two_lm = build_pose_landmarks(extended=(True, True, False, False))
        fist_lm = build_pose_landmarks(extended=(False, False, False, False), thumb_tucked=True)
        thumbs_up_lm = build_pose_landmarks(extended=(False, False, False, False), thumb_tucked=False)

        self.assertEqual(classify_hand_pose(open_lm, (1280, 720)), "open_palm")
        self.assertEqual(classify_hand_pose(two_lm, (1280, 720)), "two_finger")
        self.assertEqual(classify_hand_pose(fist_lm, (1280, 720)), "closed_fist")
        # Thumbs-up should not falsely register as closed fist.
        self.assertEqual(classify_hand_pose(thumbs_up_lm, (1280, 720)), "neutral")
        # Pinch signal overrides geometric pose.
        self.assertEqual(classify_hand_pose(open_lm, (1280, 720), pinch_signal="close"), "pinch")


class GestureEngineScrollTests(unittest.TestCase):
    def test_two_finger_scroll_debounces_and_is_distance_invariant(self) -> None:
        def run_scroll(*, scale: float) -> int:
            engine = GestureEngine(scroll_enter_ms=100, scroll_sensitivity=30.0)
            total_clicks = 0
            # Enter scroll mode
            for t in (0, 50, 110):
                act = engine.update(HandPose(400.0, 400.0, scale), "two_finger", t)
                total_clicks += act.scroll_clicks
            # Move 1.0 palm-width upward over 10 frames
            for step in range(1, 11):
                y = 400.0 - (step / 10.0) * scale
                act = engine.update(HandPose(400.0, y, scale), "two_finger", 110 + step * 33)
                self.assertTrue(act.suppress_cursor)
                total_clicks += act.scroll_clicks
            return total_clicks

        near_clicks = run_scroll(scale=180.0)
        far_clicks = run_scroll(scale=90.0)
        self.assertLess(near_clicks, -20)
        self.assertEqual(near_clicks, far_clicks)


class GestureEngineSwipeTests(unittest.TestCase):
    def test_fast_horizontal_flick_switches_desktop_and_blocks_return_stroke(self) -> None:
        engine = GestureEngine()
        scale = 120.0
        triggered = []
        # Fast straight flick left (2.0 palm-widths in 200ms -> 10 palms/s) => Ctrl+Right ("right")
        for step in range(7):
            x = 700.0 - (step / 6.0) * 2.0 * scale
            act = engine.update(HandPose(x, 360.0, scale), "open_palm", step * 33)
            if act.switch_space is not None:
                triggered.append(act.switch_space)
        self.assertEqual(triggered, ["right"])

        # Immediate return stroke right within 750ms cooldown must NOT trigger!
        for step in range(1, 7):
            x = 460.0 + (step / 6.0) * 2.0 * scale
            act = engine.update(HandPose(x, 360.0, scale), "open_palm", 250 + step * 33)
            self.assertIsNone(act.switch_space)

        # After cooldown expires, a flick right triggers previous desktop ("left").
        triggered_right = []
        for step in range(7):
            x = 400.0 + (step / 6.0) * 2.0 * scale
            act = engine.update(HandPose(x, 360.0, scale), "open_palm", 1100 + step * 33)
            if act.switch_space is not None:
                triggered_right.append(act.switch_space)
        self.assertEqual(triggered_right, ["left"])

    def test_slow_cursor_steering_with_open_palm_does_not_trigger_swipe(self) -> None:
        engine = GestureEngine()
        scale = 120.0
        # Move 2.0 palm-widths slowly over 1.2 seconds (1.67 palms/s)
        for step in range(37):
            x = 400.0 + (step / 36.0) * 2.0 * scale
            act = engine.update(HandPose(x, 360.0, scale), "open_palm", step * 33)
            self.assertIsNone(act.switch_space)

    def test_flick_survives_brief_neutral_motion_blur_frame(self) -> None:
        engine = GestureEngine()
        scale = 120.0
        poses = ["open_palm", "open_palm", "neutral", "open_palm", "open_palm"]
        triggered = []
        for step, pname in enumerate(poses):
            x = 700.0 - (step / 4.0) * 1.5 * scale
            act = engine.update(HandPose(x, 360.0, scale), pname, step * 60)
            if act.switch_space is not None:
                triggered.append(act.switch_space)
        self.assertEqual(triggered, ["right"])


class GestureEngineFistTests(unittest.TestCase):
    def test_fist_requires_open_palm_arming_dwell_and_release_before_repeat(self) -> None:
        engine = GestureEngine(fist_dwell_ms=500, fist_cooldown_ms=1000)
        pose = HandPose(500.0, 400.0, 120.0)

        # Unarmed resting fist should never minimize.
        for t in range(0, 800, 50):
            act = engine.update(pose, "closed_fist", t)
            self.assertFalse(act.minimize)

        # Arm via open_palm, then hold closed_fist for 500ms.
        engine.update(pose, "open_palm", 900)
        minimized_at = []
        for t in range(1000, 2300, 100):
            act = engine.update(pose, "closed_fist", t)
            if act.minimize:
                minimized_at.append(t)
        self.assertEqual(minimized_at, [1500])

    def test_dragging_locks_out_secondary_gestures(self) -> None:
        engine = GestureEngine()
        scale = 120.0
        for step in range(7):
            x = 700.0 - (step / 6.0) * 2.2 * scale
            act = engine.update(HandPose(x, 360.0, scale), "open_palm", step * 33, dragging=True)
            self.assertIsNone(act.switch_space)
            self.assertFalse(act.minimize)
            self.assertEqual(act.scroll_clicks, 0)


class DesktopCursorMultiGestureIntegrationTests(unittest.TestCase):
    def test_executes_scroll_swipe_and_minimize_actions(self) -> None:
        cursor = DesktopCursor()
        scale = 120.0

        with (
            patch("smart_workspace.desktop_controls.pag.size", return_value=(1440, 900)),
            patch("smart_workspace.desktop_controls.move_cursor_by", return_value=True) as mock_move,
            patch("smart_workspace.desktop_controls.scroll_content", return_value=True) as mock_scroll,
            patch("smart_workspace.desktop_controls.switch_space", return_value=True) as mock_space,
            patch("smart_workspace.desktop_controls.minimize_window", return_value=True) as mock_min,
        ):
            # 1. Two-finger scroll
            for t in (0, 60, 130):
                cursor.update_signal(HandPose(500.0, 400.0, scale), "open", t, pose_name="two_finger")
            cursor.update_signal(HandPose(500.0, 340.0, scale), "open", 165, pose_name="two_finger")
            self.assertTrue(mock_scroll.called)

            # 2. Exit scroll, arm with open_palm, hold fist to minimize
            cursor.update_signal(HandPose(500.0, 340.0, scale), "open", 300, pose_name="open_palm")
            for t in range(400, 1000, 100):
                cursor.update_signal(HandPose(500.0, 340.0, scale), "open", t, pose_name="closed_fist")
            mock_min.assert_called_once()

            # 3. Open palm fast horizontal flick to switch spaces
            for step in range(7):
                x = 700.0 - (step / 6.0) * 2.0 * scale
                cursor.update_signal(HandPose(x, 360.0, scale), "open", 1200 + step * 33, pose_name="open_palm")
            mock_space.assert_called_once_with("right")
            self.assertTrue(mock_move.called)


if __name__ == "__main__":
    unittest.main()
