import argparse
import json
import pickle
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from smart_workspace.pinch_dataset import Clip, load_clips
from smart_workspace.pinch_evaluation import RELEASE_TOLERANCE_MS, Signal, evaluate, rule_signals
from smart_workspace.pinch_features import FEATURE_NAMES


GRAB_PROBABILITY = 0.65
RELEASE_PROBABILITY = 0.35


def model_signals(clip: Clip, model) -> Iterator[Signal]:
    features = [frame.features for frame in clip.frames if frame.features is not None]
    probabilities = iter(())
    if features:
        pinch_column = list(model.classes_).index(True)
        probabilities = iter(model.predict_proba(features)[:, pinch_column])

    for frame in clip.frames:
        if frame.features is None:
            yield None
            continue
        probability = next(probabilities)
        if probability >= GRAB_PROBABILITY:
            yield "close"
        elif probability <= RELEASE_PROBABILITY:
            yield "open"
        else:
            yield "hold"


def describe_split(clips: list[Clip]) -> dict:
    tracked = [frame for clip in clips for frame in clip.frames if frame.features is not None]
    return {
        "sessions": sorted({f"{clip.participant}/{clip.session}" for clip in clips}),
        "clips": dict(Counter(clip.mode for clip in clips)),
        "label_sources": dict(Counter(clip.label_source for clip in clips)),
        "tracked_frames": {
            "pinch": sum(frame.pinching for frame in tracked),
            "no_command": sum(not frame.pinching for frame in tracked),
        },
        "skipped_frames": sum(len(clip.frames) for clip in clips) - len(tracked),
    }


def train(recordings: Path, test_session: str, output_dir: Path) -> None:
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import RandomForestClassifier

    if output_dir.exists():
        raise ValueError(f"{output_dir} already exists. Choose a new --output-dir for this run.")

    clips = load_clips(recordings)
    test_clips = [clip for clip in clips if clip.session == test_session]
    train_clips = [clip for clip in clips if clip.session != test_session]
    if not test_clips or not train_clips:
        raise ValueError("Choose a test session with recordings and leave at least one session for training.")

    frames = [frame for clip in train_clips for frame in clip.frames if frame.features is not None]
    targets = [frame.pinching for frame in frames]
    if set(targets) != {False, True}:
        raise ValueError("Training needs tracked frames from both pinch and no-command intervals.")

    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=4, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    train_split = describe_split(train_clips)
    test_split = describe_split(test_clips)
    print(f"Training sessions {', '.join(train_split['sessions'])} with {len(frames)} usable frames.")
    print(f"Held-out sessions {', '.join(test_split['sessions'])}.")
    model.fit([frame.features for frame in frames], targets)

    report = {
        "training": train_split,
        "test": test_split,
        "release_tolerance_ms": RELEASE_TOLERANCE_MS,
        "model": {
            "scikit_learn_version": sklearn_version,
            "feature_names": FEATURE_NAMES,
            "grab_probability": GRAB_PROBABILITY,
            "release_probability": RELEASE_PROBABILITY,
        },
        "threshold_rule": evaluate(test_clips, rule_signals),
        "random_forest": evaluate(test_clips, lambda clip: model_signals(clip, model)),
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pinch-training-", dir=output_dir.parent) as temp:
        staging = Path(temp)
        with (staging / "pinch_model.pkl").open("wb") as file:
            pickle.dump({"estimator": model, **report["model"]}, file, protocol=5)
        (staging / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)

    for name in ("threshold_rule", "random_forest"):
        result = report[name]
        rate = result["accidental_grabs_per_minute"]
        rate_text = f"{rate:.2f} per minute" if rate is not None else "no ordinary test footage"
        print(
            f"{name.replace('_', ' ').capitalize()}  |  "
            f"Missed grabs {result['missed_grabs']}/{result['pinch_trials']}  |  "
            f"Early drops {result['early_drops']}  |  "
            f"Late or missing drops {result['late_or_missing_drops']}  |  "
            f"Accidental grabs {result['accidental_grabs']} ({rate_text})"
        )
    if test_split["label_sources"].get("threshold_reviewed"):
        print("Review the held-out pinch marks by eye. They include threshold-suggested labels.")
    print(f"Saved results to {output_dir.resolve()}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a pose-based pinch Random Forest.")
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--test-session", default="S01", help="Hold out this session ID from training")
    parser.add_argument("--output-dir", type=Path, default=Path("models/pinch"))
    args = parser.parse_args()
    try:
        train(args.recordings, args.test_session, args.output_dir)
    except ModuleNotFoundError as error:
        if error.name != "sklearn":
            raise
        parser.exit(1, "Install the packages in requirements-training.txt to train.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
