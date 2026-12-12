from dataclasses import dataclass
from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


CLUSTER_FEATURES = [
    "time_in_hospital",
    "n_lab_procedures",
    "n_procedures",
    "n_medications",
    "n_outpatient",
    "n_inpatient",
    "n_emergency",
]


@dataclass
class ClusteringResult:
    dataframe: pd.DataFrame
    summary: pd.DataFrame
    model: KMeans
    scaled_features: np.ndarray


@dataclass
class ClusterInferenceModel:
    scaler: StandardScaler
    model: KMeans
    cluster_sizes: dict[int, int]
    readmission_rates: dict[int, float]
    profiles: dict[int, dict[str, float]]


def fit_cluster_inference_model(
    df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> ClusterInferenceModel:
    """Fit clustering and store the observed readmission rate/profile per group."""
    features = df[CLUSTER_FEATURES]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )
    cluster_ids = model.fit_predict(scaled_features)
    clustered = df.assign(cluster=cluster_ids)

    readmission_rates = (
        clustered.groupby("cluster")["readmitted"].mean().to_dict()
    )
    cluster_sizes = clustered["cluster"].value_counts().sort_index().to_dict()
    profile_frame = clustered.groupby("cluster")[CLUSTER_FEATURES].mean()
    profiles = {
        int(cluster_id): {
            feature: float(value)
            for feature, value in profile.items()
        }
        for cluster_id, profile in profile_frame.iterrows()
    }

    return ClusterInferenceModel(
        scaler=scaler,
        model=model,
        cluster_sizes={
            int(cluster_id): int(size)
            for cluster_id, size in cluster_sizes.items()
        },
        readmission_rates={
            int(cluster_id): float(rate)
            for cluster_id, rate in readmission_rates.items()
        },
        profiles=profiles,
    )


def predict_patient_cluster(
    cluster_model: ClusterInferenceModel,
    inputs: Mapping[str, object],
) -> int:
    """Assign one patient to a cluster using the fitted training scaler/model."""
    features = pd.DataFrame(
        [{feature: inputs[feature] for feature in CLUSTER_FEATURES}]
    )
    scaled_features = cluster_model.scaler.transform(features)
    return int(cluster_model.model.predict(scaled_features)[0])


def run_clustering(
    df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> ClusteringResult:
    """Scale patient features and fit a k-means clustering model."""
    features = df[CLUSTER_FEATURES]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )
    clustered = df.copy()
    clustered["cluster"] = model.fit_predict(scaled_features)

    cluster_summary = clustered.groupby("cluster")[CLUSTER_FEATURES].mean()
    cluster_summary["readmission_rate"] = (
        clustered.groupby("cluster")["readmitted"].mean()
    )
    cluster_summary["count"] = clustered["cluster"].value_counts().sort_index()

    return ClusteringResult(clustered, cluster_summary, model, scaled_features)


def plot_elbow(
    scaled_features: np.ndarray,
    k_range=range(2, 11),
    show: bool = True,
) -> None:
    """Plot the k-means elbow curve."""
    inertias = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(scaled_features)
        inertias.append(model.inertia_)

    plt.plot(list(k_range), inertias, marker="o")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Choosing k")
    if show:
        plt.show()


def plot_cluster_readmission_rates(
    result: ClusteringResult,
    show: bool = True,
) -> None:
    """Plot readmission rate for each cluster."""
    result.summary["readmission_rate"].plot(
        kind="bar", edgecolor="black"
    )
    plt.xlabel("Cluster")
    plt.ylabel("Readmission Rate")
    plt.title("Readmission Rate by Patient Cluster")
    plt.xticks(rotation=0)
    plt.ylim(0, 1)
    if show:
        plt.show()

