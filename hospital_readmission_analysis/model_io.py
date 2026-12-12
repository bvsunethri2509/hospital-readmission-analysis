import pickle
from pathlib import Path

from hospital_readmission_analysis.modeling import (
    MODEL_ARTIFACT_VERSION,
    InferenceModel,
)


def save_inference_model(model: InferenceModel, path: str | Path) -> None:
    """Save a trained inference model as a pickle file."""
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(model, file)


def load_inference_model(path: str | Path) -> InferenceModel:
    """Load a pickle created by this project's training script."""
    model_path = Path(path)
    with model_path.open("rb") as file:
        model = pickle.load(file)
    if (
        not isinstance(model, InferenceModel)
        or getattr(model, "artifact_version", None) != MODEL_ARTIFACT_VERSION
    ):
        raise ValueError(
            "The saved model is incompatible with the current app. "
            "Run `python train_model.py` to retrain it."
        )
    return model
