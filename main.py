from pathlib import Path

from hospital_readmission_analysis.clustering import (
    plot_cluster_readmission_rates,
    plot_elbow,
    run_clustering,
)
from hospital_readmission_analysis.data import load_data
from hospital_readmission_analysis.eda import (
    plot_exploration,
    print_exploration_summary,
)
from hospital_readmission_analysis.modeling import (
    plot_confusion_matrix,
    plot_feature_coefficients,
    train_logistic_model,
)
from hospital_readmission_analysis.survival import plot_kaplan_meier


def main() -> None:
    project_root = Path(__file__).resolve().parent
    df = load_data(project_root / "hospital_readmissions.csv")

    print_exploration_summary(df)
    plot_exploration(df)

    plot_kaplan_meier(df)

    clustering = run_clustering(df)
    plot_elbow(clustering.scaled_features)
    print("\nCluster summary:")
    print(clustering.summary)
    plot_cluster_readmission_rates(clustering)

    model_result = train_logistic_model(df)
    print(f"\nAccuracy: {model_result.accuracy:.4f}")
    print("Confusion matrix:")
    print(model_result.confusion)
    print(f"ROC-AUC: {model_result.roc_auc:.4f}")
    print("\nTop feature coefficients:")
    print(model_result.coefficients.head(15).to_string(index=False))
    plot_confusion_matrix(model_result)
    plot_feature_coefficients(model_result)


if __name__ == "__main__":
    main()
