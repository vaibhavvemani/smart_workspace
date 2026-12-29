import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smart_workspace.cursor_mapping import HandPose, RelativeCursorMapper
from smart_workspace.desktop_controls import DesktopCursor
from smart_workspace.gesture_model import GestureModel, load_gesture_model
from smart_workspace.pose_features import POSE_FEATURE_NAMES, pose_features
from smart_workspace.recording import GestureTrial, PinchTrial, clip_labels
from smart_workspace.window_drag import detect_snap_zone, snap_zone_frame
from tests.test_cursor_control import FakePyAutoGUI, FakeWindowDragger
from tests.test_multi_gestures import build_pose_landmarks


class PoseFeaturesTests(unittest.TestCase):
    def test_feature_count_and_distance_invariance(self) -> None:
        near = build_pose_landmarks(extended=(True, True, False, False), scale=0.16)
        far = build_pose_landmarks(extended=(True, True, False, False), scale=0.08)

        f_near = pose_features(near, 1280, 720)
        f_far = pose_features(far, 1280, 720)

        self.assertIsNotNone(f_near)
        self.assertIsNotNone(f_far)
        self.assertEqual(len(f_near), len(POSE_FEATURE_NAMES))
        for a, b in zip(f_near, f_far, strict=True):
            self.assertAlmostEqual(a, b, places=5)


class GestureTrialRecordingTests(unittest.TestCase):
    def test_multi_gesture_trial_suggests_start_and_release_frames(self) -> None:
        trial = GestureTrial("two_finger")
        # 2 seconds context -> neutral ready -> two_finger hold -> release -> 2s tail
        self.assertIsNotNone(trial.observe(0, 0, pose_name="open_palm"))
        self.assertIsNotNone(trial.observe(10, 2100, pose_name="open_palm"))
        self.assertIsNotNone(trial.observe(11, 2200, pose_name="two_finger"))
        self.assertEqual(trial.start_frame, 11)
        self.assertIsNotNone(trial.observe(20, 3000, pose_name="open_palm"))
        self.assertEqual(trial.release_frame, 20)
        # End after 2000ms post-release context
        self.assertIsNone(trial.observe(40, 5100, pose_name="open_palm"))

        labels = clip_labels(
            41, trial.start_frame, trial.release_frame, trial.suggestions(), gesture_label="two_finger"
        )
        self.assertEqual(labels["source"], "rule_reviewed")
        self.assertEqual(
            [(seg["label"], seg["start_frame"], seg["end_frame_exclusive"]) for seg in labels["segments"]],
            [("no_command", 0, 11), ("two_finger", 11, 20), ("no_command", 20, 41)],
        )

    def test_pinch_trial_backward_compatible(self) -> None:
        trial = PinchTrial()
        trial.observe(0, 0, 0.7)
        trial.observe(5, 2100, 0.7)
        trial.observe(6, 2200, 0.15)
        trial.observe(12, 2800, 0.6)
        self.assertEqual(trial.start_frame, 6)
        self.assertEqual(trial.release_frame, 12)


class EdgeSnapTests(unittest.TestCase):
    def test_detects_left_right_and_full_snap_zones(self) -> None:
        self.assertEqual(detect_snap_zone(10, 400, (1440, 900)), "left")
        self.assertEqual(detect_snap_zone(1430, 400, (1440, 900)), "right")
        self.assertEqual(detect_snap_zone(700, 10, (1440, 900)), "full")
        self.assertIsNone(detect_snap_zone(700, 450, (1440, 900)))

        self.assertEqual(snap_zone_frame("left", (1440, 900), top_inset_px=28), (0.0, 28.0, 720.0, 872.0))
        self.assertEqual(snap_zone_frame("right", (1440, 900), top_inset_px=28), (720.0, 28.0, 720.0, 872.0))
        self.assertEqual(snap_zone_frame("full", (1440, 900), top_inset_px=28), (0.0, 28.0, 1440.0, 872.0))

    def test_releasing_window_at_left_edge_snaps_window(self) -> None:
        class SnapTrackingDragger(FakeWindowDragger):
            def __init__(self) -> None:
                super().__init__(acquirable=True)
                self.snapped: list[str] = []

            def snap_to_zone(self, zone: str, screen_size: tuple[int, int]) -> bool:
                self.snapped.append(zone)
                return True

        fake = FakePyAutoGUI(start=(40, 450))
        dragger = SnapTrackingDragger()
        cursor = DesktopCursor(
            mapper=RelativeCursorMapper(warmup_frames=0),
            window_dragger=dragger,
            release_debounce_ms=60,
            click_deadzone_px=5.0,
        )
        with patch("smart_workspace.desktop_controls.pag", fake):
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "open", 0)
            cursor.update_signal(HandPose(500.0, 300.0, 100.0), "close", 33)
            # Pull far left to hit the left edge snap zone
            cursor.update_signal(HandPose(460.0, 300.0, 100.0), "close", 66)
            cursor.update_signal(HandPose(420.0, 300.0, 100.0), "close", 99)
            self.assertEqual(cursor.last_action.active_gesture, "Snap left half")
            # Release triggers snap
            cursor.update_signal(HandPose(420.0, 300.0, 100.0), "open", 132)
            cursor.update_signal(HandPose(420.0, 300.0, 100.0), "open", 200)

        self.assertEqual(dragger.snapped, ["left"])


class GestureModelRoundTripTests(unittest.TestCase):
    def test_multiclass_model_predicts_and_falls_back_for_untrained_poses(self) -> None:
        try:
            import pickle
            from sklearn import __version__ as sklearn_version
            from sklearn.ensemble import RandomForestClassifier
        except ModuleNotFoundError:
            self.skipTest("scikit-learn not installed in base environment")

        f_open = pose_features(build_pose_landmarks(extended=(True, True, True, True)), 1280, 720)
        f_two = pose_features(build_pose_landmarks(extended=(True, True, False, False)), 1280, 720)
        f_fist = pose_features(build_pose_landmarks(extended=(False, False, False, False), thumb_tucked=True), 1280, 720)
        assert f_open and f_two and f_fist

        X = [f_open] * 20 + [f_fist] * 20
        y = ["no_command"] * 20 + ["closed_fist"] * 20
        est = RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gesture_model.pkl"
            with path.open("wb") as file:
                pickle.dump(
                    {
                        "estimator": est,
                        "scikit_learn_version": sklearn_version,
                        "feature_names": POSE_FEATURE_NAMES,
                        "grab_probability": 0.65,
                        "release_probability": 0.35,
                    },
                    file,
                )
            loaded = load_gesture_model(path)
            self.assertIsInstance(loaded, GestureModel)
            pose_fist, _, _ = loaded.predict_pose(f_fist, fallback_pose="neutral")
            self.assertEqual(pose_fist, "closed_fist")
            # `two_finger` wasn't in training classes, so fallback rule is preserved cleanly.
            pose_two, _, _ = loaded.predict_pose(f_open, fallback_pose="two_finger")
            self.assertEqual(pose_two, "two_finger")


if __name__ == "__main__":
    unittest.main()
