import argparse
import json
import pickle
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from smart_workspace.gesture_dataset import GestureClip, load_gesture_clips
from smart_workspace.gesture_model import DEFAULT_POSE_THRESHOLDS, GestureModel
from smart_workspace.gestures import Signal, threshold_signal
from smart_workspace.pinch_evaluation import RELEASE_TOLERANCE_MS, replay_drag_intervals
from smart_workspace.pinch_model import GRAB_PROBABILITY, RELEASE_PROBABILITY, probability_signal
from smart_workspace.pose_features import POSE_FEATURE_NAMES


def _clip_rule_pinch_signals(clip: GestureClip) -> Iterable[Signal]:
    for frame in clip.frames:
        yield threshold_signal(frame.rule_ratio)


def _clip_model_pinch_signals(clip: GestureClip, model: GestureModel) -> Iterable[Signal]:
    features = [f.features for f in clip.frames if f.features is not None]
    if not features or "pinch" not in model.classes:
        for _ in clip.frames:
            yield None
        return

    pinch_col = list(model.classes).index("pinch")
    probs = iter(model.estimator.predict_proba(features)[:, pinch_col])
    for frame in clip.frames:
        if frame.features is None:
            yield None
        else:
            yield probability_signal(float(next(probs)), model.grab_probability, model.release_probability)


def _evaluate_pinch_replay(
    clips: list[GestureClip],
    signals_for: Callable[[GestureClip], Iterable[Signal]],
) -> dict:
    trials = []
    ordinary = []
    for clip in clips:
        drags = replay_drag_intervals(clip, signals_for(clip))  # type: ignore[arg-type]
        if clip.mode == "ordinary":
            ordinary.append({
                "clip": clip.name,
                "duration_ms": clip.frames[-1].timestamp_ms,
                "accidental_grabs": len(drags),
            })
            continue
        if clip.mode != "pinch":
            continue

        for label, start, release in clip.intervals:
            if label != "pinch":
                continue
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

    grabbed = [t for t in trials if t["grab_delay_ms"] is not None]
    ordinary_minutes = sum(item["duration_ms"] for item in ordinary) / 60_000
    accidental_grabs = sum(item["accidental_grabs"] for item in ordinary)
    return {
        "pinch_trials": len(trials),
        "missed_grabs": len(trials) - len(grabbed),
        "median_grab_delay_ms": median(t["grab_delay_ms"] for t in grabbed) if grabbed else None,
        "early_drops": sum(
            t["drop_delay_ms"] is not None and t["drop_delay_ms"] < -RELEASE_TOLERANCE_MS
            for t in grabbed
        ),
        "late_or_missing_drops": sum(
            t["drop_delay_ms"] is None or t["drop_delay_ms"] > RELEASE_TOLERANCE_MS
            for t in grabbed
        ),
        "regrabs": sum(t["regrabs"] for t in trials),
        "ordinary_minutes": ordinary_minutes,
        "accidental_grabs": accidental_grabs,
        "accidental_grabs_per_minute": accidental_grabs / ordinary_minutes if ordinary_minutes else None,
    }


def _evaluate_multiclass_frames(
    clips: list[GestureClip],
    model: GestureModel,
    trained_classes: list[str],
) -> dict:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    tracked = [f for clip in clips for f in clip.frames if f.features is not None]
    if not tracked:
        return {}

    y_true = [f.label for f in tracked]
    # Map geometric rules into the trained label set (unknown poses -> no_command).
    trained_set = set(trained_classes)
    y_rule = [
        f.rule_pose if (f.rule_pose is not None and f.rule_pose in trained_set) else "no_command"
        for f in tracked
    ]

    prob_matrix = model.estimator.predict_proba([f.features for f in tracked])
    y_rf: list[str] = []
    for row in prob_matrix:
        best_gesture = None
        best_prob = -1.0
        for idx, label in enumerate(model.classes):
            if label == "no_command":
                continue
            prob = float(row[idx])
            if prob >= model.pose_thresholds.get(label, 0.60) and prob > best_prob:
                best_gesture = label
                best_prob = prob
        y_rf.append(best_gesture if best_gesture is not None else "no_command")

    labels = sorted(set(trained_classes) | set(y_true))

    def summarize(preds: list[str]) -> dict:
        prec, rec, f1, supp = precision_recall_fscore_support(
            y_true, preds, labels=labels, zero_division=0
        )
        per_class = {
            label: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(score),
                "support": int(cnt),
            }
            for label, p, r, score, cnt in zip(labels, prec, rec, f1, supp, strict=True)
        }
        present_f1s = [v["f1"] for v in per_class.values() if v["support"] > 0]
        cm = confusion_matrix(y_true, preds, labels=labels).tolist()
        return {
            "macro_f1": float(sum(present_f1s) / len(present_f1s)) if present_f1s else 0.0,
            "per_class": per_class,
            "confusion_matrix": {"labels": labels, "matrix": cm},
        }

    return {
        "tracked_frames": len(tracked),
        "rule_baseline": summarize(y_rule),
        "random_forest": summarize(y_rf),
    }


def describe_split(clips: list[GestureClip]) -> dict:
    tracked = [f for clip in clips for f in clip.frames if f.features is not None]
    return {
        "sessions": sorted({f"{clip.participant}/{clip.session}" for clip in clips}),
        "distances_cm": sorted({clip.distance_cm for clip in clips if clip.distance_cm is not None}),
        "clips": dict(Counter(clip.mode for clip in clips)),
        "label_sources": dict(Counter(clip.label_source for clip in clips)),
        "tracked_frames": dict(Counter(f.label for f in tracked)),
        "skipped_frames": sum(len(clip.frames) for clip in clips) - len(tracked),
    }


def train(recordings: Path, test_sessions: list[str], output_dir: Path) -> None:
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import RandomForestClassifier

    if output_dir.exists():
        raise ValueError(f"{output_dir} already exists. Choose a new --output-dir for this run.")

    clips = load_gesture_clips(recordings)
    test_set = set(test_sessions)
    test_clips = [clip for clip in clips if clip.session in test_set]
    train_clips = [clip for clip in clips if clip.session not in test_set]
    if not test_clips or not train_clips:
        raise ValueError("Choose held-out test session(s) with recordings and leave at least one session for training.")

    frames = [f for clip in train_clips for f in clip.frames if f.features is not None]
    targets = [f.label for f in frames]
    distinct_labels = sorted(set(targets))
    if len(distinct_labels) < 2 or "no_command" not in distinct_labels:
        raise ValueError("Training needs tracked frames from `no_command` and at least one gesture class.")

    estimator = RandomForestClassifier(
        n_estimators=150,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    train_split = describe_split(train_clips)
    test_split = describe_split(test_clips)
    print(f"Training sessions {', '.join(train_split['sessions'])} with {len(frames)} usable frames across {distinct_labels}.")
    print(f"Held-out sessions {', '.join(test_split['sessions'])}.")
    estimator.fit([f.features for f in frames], targets)

    gesture_model = GestureModel(
        estimator,
        grab_probability=GRAB_PROBABILITY,
        release_probability=RELEASE_PROBABILITY,
        pose_thresholds=DEFAULT_POSE_THRESHOLDS,
    )

    frame_eval = _evaluate_multiclass_frames(test_clips, gesture_model, distinct_labels)
    pinch_rule_eval = _evaluate_pinch_replay(test_clips, _clip_rule_pinch_signals)
    pinch_rf_eval = _evaluate_pinch_replay(
        test_clips, lambda clip: _clip_model_pinch_signals(clip, gesture_model)
    )

    model_meta = {
        "scikit_learn_version": sklearn_version,
        "feature_names": POSE_FEATURE_NAMES,
        "classes": list(gesture_model.classes),
        "grab_probability": GRAB_PROBABILITY,
        "release_probability": RELEASE_PROBABILITY,
        "pose_thresholds": DEFAULT_POSE_THRESHOLDS,
    }
    report = {
        "training": train_split,
        "test": test_split,
        "release_tolerance_ms": RELEASE_TOLERANCE_MS,
        "model": model_meta,
        "multiclass_frames": frame_eval,
        "threshold_rule": pinch_rule_eval,
        "random_forest": pinch_rf_eval,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gesture-training-", dir=output_dir.parent) as temp:
        staging = Path(temp)
        with (staging / "gesture_model.pkl").open("wb") as file:
            pickle.dump({"estimator": estimator, **model_meta}, file, protocol=5)
        (staging / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)

    if frame_eval:
        rule_f1 = frame_eval["rule_baseline"]["macro_f1"]
        rf_f1 = frame_eval["random_forest"]["macro_f1"]
        print(f"Held-out multi-class Macro-F1  |  Rule baseline: {rule_f1:.3f}  |  Random Forest: {rf_f1:.3f}")
        for label, stats in frame_eval["random_forest"]["per_class"].items():
            if stats["support"] > 0:
                print(
                    f"  {label:12s}  P={stats['precision']:.1%}  R={stats['recall']:.1%}  "
                    f"F1={stats['f1']:.3f}  (n={stats['support']})"
                )

    for name in ("threshold_rule", "random_forest"):
        result = report[name]
        rate = result["accidental_grabs_per_minute"]
        rate_text = f"{rate:.2f} / min" if rate is not None else "no ordinary test footage"
        print(
            f"{name.replace('_', ' ').capitalize():15s} | "
            f"Pinch missed {result['missed_grabs']}/{result['pinch_trials']} | "
            f"Accidental grabs {result['accidental_grabs']} ({rate_text})"
        )
    print(f"Saved multi-class gesture model to {output_dir.resolve()}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a multi-class pose Random Forest.")
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument(
        "--test-session",
        action="append",
        help="Hold out this session ID from training (pass multiple times to hold out several; default: S01)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("models/gestures"))
    args = parser.parse_args()
    test_sessions = args.test_session or ["S01"]
    try:
        train(args.recordings, test_sessions, args.output_dir)
    except ModuleNotFoundError as error:
        if error.name != "sklearn":
            raise
        parser.exit(1, "Install the packages in requirements-training.txt to train.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
