import pickle
from pathlib import Path
from typing import TYPE_CHECKING

from smart_workspace.gestures import PoseName, Signal
from smart_workspace.pinch_model import GRAB_PROBABILITY, RELEASE_PROBABILITY, probability_signal
from smart_workspace.pose_features import POSE_FEATURE_NAMES

if TYPE_CHECKING:
    from sklearn.ensemble import RandomForestClassifier

DEFAULT_POSE_THRESHOLDS: dict[str, float] = {
    "pinch": GRAB_PROBABILITY,
    "two_finger": 0.60,
    "open_palm": 0.60,
    "closed_fist": 0.65,
}


class GestureModel:
    """Multi-class pose Random Forest for live gesture recognition."""

    def __init__(
        self,
        estimator: "RandomForestClassifier",
        *,
        grab_probability: float = GRAB_PROBABILITY,
        release_probability: float = RELEASE_PROBABILITY,
        pose_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.estimator = estimator
        self.classes: tuple[str, ...] = tuple(str(c) for c in estimator.classes_)
        self.trained_gestures: frozenset[str] = frozenset(c for c in self.classes if c != "no_command")
        self.grab_probability = grab_probability
        self.release_probability = release_probability
        self.pose_thresholds = {**DEFAULT_POSE_THRESHOLDS, **(pose_thresholds or {})}
        self._class_indices = {label: idx for idx, label in enumerate(self.classes)}

    def predict_probabilities(self, features: tuple[float, ...]) -> dict[str, float]:
        probs = self.estimator.predict_proba([features])[0]
        return {label: float(probs[idx]) for label, idx in self._class_indices.items()}

    def predict_pinch_signal(self, features: tuple[float, ...]) -> tuple[Signal, float | None]:
        probs = self.predict_probabilities(features)
        if "pinch" not in probs:
            return None, None
        score = probs["pinch"]
        return probability_signal(score, self.grab_probability, self.release_probability), score

    def predict_pose(
        self,
        features: tuple[float, ...],
        *,
        fallback_pose: PoseName | None = None,
    ) -> tuple[PoseName, float, dict[str, float]]:
        """Predict the active pose, falling back to geometric rules only for untrained poses."""
        probs = self.predict_probabilities(features)
        best_gesture: str | None = None
        best_prob = -1.0
        for label in self.trained_gestures:
            prob = probs.get(label, 0.0)
            threshold = self.pose_thresholds.get(label, 0.60)
            if prob >= threshold and prob > best_prob:
                best_gesture = label
                best_prob = prob

        if best_gesture is not None:
            return best_gesture, best_prob, probs  # type: ignore[return-value]

        if (
            fallback_pose is not None
            and fallback_pose != "neutral"
            and fallback_pose not in self.trained_gestures
        ):
            return fallback_pose, 1.0, probs

        return "neutral", probs.get("no_command", 0.0), probs


class _GestureModelUnpickler(pickle.Unpickler):
    # Limit loading strictly to scikit-learn forest/tree and NumPy array primitives.
    allowed = {
        ("sklearn.ensemble._forest", "RandomForestClassifier"),
        ("sklearn.tree._classes", "DecisionTreeClassifier"),
        ("sklearn.tree._tree", "Tree"),
        ("numpy", "dtype"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"Unexpected model type {module}.{name}")
        return super().find_class(module, name)


def load_gesture_model(path: Path) -> GestureModel:
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import RandomForestClassifier

    try:
        with path.open("rb") as file:
            artifact = _GestureModelUnpickler(file).load()
        estimator = artifact["estimator"]
        if artifact["scikit_learn_version"] != sklearn_version:
            required = artifact["scikit_learn_version"]
            raise ValueError(f"This model needs scikit-learn {required}; found {sklearn_version}.")
        if (
            not isinstance(estimator, RandomForestClassifier)
            or tuple(artifact["feature_names"]) != POSE_FEATURE_NAMES
            or estimator.n_features_in_ != len(POSE_FEATURE_NAMES)
        ):
            raise ValueError("This model does not match the multi-class gesture feature format.")
        grab = float(artifact.get("grab_probability", GRAB_PROBABILITY))
        release = float(artifact.get("release_probability", RELEASE_PROBABILITY))
        if not 0 <= release < grab <= 1:
            raise ValueError("This model has invalid grab or release probabilities.")
        thresholds = {
            str(k): float(v) for k, v in artifact.get("pose_thresholds", DEFAULT_POSE_THRESHOLDS).items()
        }
    except (AttributeError, EOFError, KeyError, TypeError, pickle.UnpicklingError) as error:
        raise ValueError(f"Could not read gesture model {path}: {error}") from error

    estimator.n_jobs = 1
    return GestureModel(
        estimator,
        grab_probability=grab,
        release_probability=release,
        pose_thresholds=thresholds,
    )
