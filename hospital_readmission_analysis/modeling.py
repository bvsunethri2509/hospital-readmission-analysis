from collections.abc import Mapping
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hospital_readmission_analysis.clustering import (
    ClusterInferenceModel,
    fit_cluster_inference_model,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


NUMERIC_FEATURES = [
    "time_in_hospital",
    "n_lab_procedures",
    "n_procedures",
    "n_medications",
    "n_outpatient",
    "n_inpatient",
    "n_emergency",
]
CATEGORICAL_FEATURES = ["age", "medical_specialty", "diag_1"]
MODEL_ARTIFACT_VERSION = 3


@dataclass
class ModelResult:
    model: LogisticRegression
    features: pd.DataFrame
    categorical_levels: dict[str, tuple[str, ...]]
    y_test: pd.Series
    y_pred: pd.Series
    y_prob: pd.Series
    accuracy: float
    confusion: np.ndarray
    roc_auc: float
    coefficients: pd.DataFrame


@dataclass
class InferenceModel:
    artifact_version: int
    model: LogisticRegression
    clustering: ClusterInferenceModel
    feature_columns: tuple[str, ...]
    categorical_levels: dict[str, tuple[str, ...]]
    numeric_ranges: dict[str, tuple[int, int]]
    numeric_defaults: dict[str, int]
    categorical_defaults: dict[str, str]


def _encode_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, tuple[str, ...]]]:
    categorical_levels = {
        feature: tuple(pd.Categorical(df[feature]).categories.tolist())
        for feature in CATEGORICAL_FEATURES
    }
    categorical_data = df[CATEGORICAL_FEATURES].copy()
    for feature, categories in categorical_levels.items():
        categorical_data[feature] = pd.Categorical(
            categorical_data[feature],
            categories=categories,
        )
    X_categorical = pd.get_dummies(
        categorical_data,
        drop_first=True,
    )
    X = pd.concat([df[NUMERIC_FEATURES], X_categorical], axis=1)
    return X, categorical_levels


def train_logistic_model(
    df: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
) -> ModelResult:
    """Train and evaluate a logistic regression readmission model."""
    X, categorical_levels = _encode_features(df)
    y = df["readmitted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = pd.Series(model.predict(X_test), index=X_test.index)
    y_prob = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)

    accuracy = accuracy_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    coefficients = pd.DataFrame({
        "feature": X.columns,
        "coefficient": model.coef_[0],
    })
    coefficients["abs_coef"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values(
        "abs_coef",
        ascending=False,
    )

    return ModelResult(
        model=model,
        features=X,
        categorical_levels=categorical_levels,
        y_test=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        accuracy=accuracy,
        confusion=confusion,
        roc_auc=roc_auc,
        coefficients=coefficients,
    )


def fit_inference_model(df: pd.DataFrame) -> InferenceModel:
    """Fit prediction and clustering models using all available training rows."""
    X, categorical_levels = _encode_features(df)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, df["readmitted"])

    return InferenceModel(
        artifact_version=MODEL_ARTIFACT_VERSION,
        model=model,
        clustering=fit_cluster_inference_model(df),
        feature_columns=tuple(X.columns),
        categorical_levels=categorical_levels,
        numeric_ranges={
            feature: (int(df[feature].min()), int(df[feature].max()))
            for feature in NUMERIC_FEATURES
        },
        numeric_defaults={
            feature: int(df[feature].median())
            for feature in NUMERIC_FEATURES
        },
        categorical_defaults={
            feature: str(df[feature].mode().iloc[0])
            for feature in CATEGORICAL_FEATURES
        },
    )


def prepare_inference_features(
    inputs: Mapping[str, object],
    feature_columns: pd.Index | tuple[str, ...],
    categorical_levels: dict[str, tuple[str, ...]],
) -> pd.DataFrame:
    """Encode one patient using the same feature columns as the trained model."""
    required_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing = sorted(set(required_features).difference(inputs))
    if missing:
        raise ValueError(f"Missing input features: {', '.join(missing)}")

    row = pd.DataFrame([{feature: inputs[feature] for feature in required_features}])
    for feature, categories in categorical_levels.items():
        value = row.at[0, feature]
        if value not in categories:
            raise ValueError(f"Unknown value for {feature}: {value}")
        row[feature] = pd.Categorical(row[feature], categories=categories)

    X_numeric = row[NUMERIC_FEATURES]
    X_categorical = pd.get_dummies(
        row[CATEGORICAL_FEATURES],
        drop_first=True,
    )
    X = pd.concat([X_numeric, X_categorical], axis=1)
    return X.reindex(columns=feature_columns, fill_value=0)


def plot_confusion_matrix(result: ModelResult, show: bool = True) -> None:
    """Visualize the logistic regression confusion matrix."""
    cm = result.confusion
    plt.figure(figsize=(6, 4))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.xticks([0, 1], ["Not Readmitted", "Readmitted"])
    plt.yticks([0, 1], ["Not Readmitted", "Readmitted"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)

    if show:
        plt.show()


def plot_feature_coefficients(
    result: ModelResult,
    top_n: int = 15,
    show: bool = True,
) -> None:
    """Plot the largest logistic regression coefficients."""
    top = result.coefficients.head(top_n)
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["coefficient"], edgecolor="black")
    plt.xlabel("Coefficient")
    plt.title(f"Top {top_n} Features by Importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    if show:
        plt.show()

