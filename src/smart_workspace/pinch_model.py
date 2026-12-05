import pickle
from pathlib import Path
from typing import TYPE_CHECKING

from smart_workspace.gestures import Signal
from smart_workspace.pinch_features import FEATURE_NAMES

if TYPE_CHECKING:
    from sklearn.ensemble import RandomForestClassifier


GRAB_PROBABILITY = 0.65
RELEASE_PROBABILITY = 0.35


def probability_signal(
    probability: float,
    grab_probability: float = GRAB_PROBABILITY,
    release_probability: float = RELEASE_PROBABILITY,
) -> Signal:
    if probability >= grab_probability:
        return "close"
    if probability <= release_probability:
        return "open"
    return "hold"


class PinchModel:
    def __init__(
        self, estimator: "RandomForestClassifier", grab_probability: float, release_probability: float
    ) -> None:
        self.estimator = estimator
        self.grab_probability = grab_probability
        self.release_probability = release_probability
        self.pinch_column = list(estimator.classes_).index(True)

    def predict(self, features: tuple[float, ...]) -> tuple[Signal, float]:
        score = float(self.estimator.predict_proba([features])[0, self.pinch_column])
        return probability_signal(score, self.grab_probability, self.release_probability), score


class _PinchModelUnpickler(pickle.Unpickler):
    # Limit the loader to the classes used by the trainer's forest and NumPy arrays.
    allowed = {
        ("sklearn.ensemble._forest", "RandomForestClassifier"),
        ("sklearn.tree._classes", "DecisionTreeClassifier"),
        ("sklearn.tree._tree", "Tree"),
        ("numpy", "dtype"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "scalar"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"Unexpected model type {module}.{name}")
        return super().find_class(module, name)


def load_pinch_model(path: Path) -> PinchModel:
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import RandomForestClassifier

    try:
        with path.open("rb") as file:
            artifact = _PinchModelUnpickler(file).load()
        estimator = artifact["estimator"]
        if artifact["scikit_learn_version"] != sklearn_version:
            required = artifact["scikit_learn_version"]
            raise ValueError(f"This model needs scikit-learn {required}; found {sklearn_version}.")
        if (
            not isinstance(estimator, RandomForestClassifier)
            or tuple(artifact["feature_names"]) != FEATURE_NAMES
            or estimator.n_features_in_ != len(FEATURE_NAMES)
            or set(estimator.classes_) != {False, True}
        ):
            raise ValueError("This model does not match the pinch feature format.")
        grab = float(artifact["grab_probability"])
        release = float(artifact["release_probability"])
        if not 0 <= release < grab <= 1:
            raise ValueError("This model has invalid grab or release probabilities.")
    except (AttributeError, EOFError, KeyError, TypeError, pickle.UnpicklingError) as error:
        raise ValueError(f"Could not read pinch model {path}: {error}") from error

    # Predict one live frame at a time without scheduling a thread pool on each frame.
    estimator.n_jobs = 1
    return PinchModel(estimator, grab, release)
