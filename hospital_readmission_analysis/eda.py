import matplotlib.pyplot as plt
import pandas as pd


def print_exploration_summary(df: pd.DataFrame) -> None:
    """Print basic dataset and target summaries."""
    print(f"Dataset shape: {df.shape}")
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nReadmission distribution:")
    print(df["readmitted"].value_counts())
    print("\nAverage features by readmission status:")
    print(
        df.groupby("readmitted")[[
            "time_in_hospital",
            "n_lab_procedures",
            "n_medications",
            "n_inpatient",
        ]].mean()
    )


def plot_exploration(df: pd.DataFrame, show: bool = True) -> None:
    """Create the basic exploratory plots used in the analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].hist(df["time_in_hospital"], bins=14, edgecolor="black")
    axes[0].set(
        xlabel="Days in Hospital",
        ylabel="Count",
        title="Distribution of Length of Stay",
    )

    df["readmitted"].value_counts().sort_index().plot(
        kind="bar", ax=axes[1], edgecolor="black"
    )
    axes[1].set(
        xlabel="Readmitted",
        ylabel="Count",
        title="Readmission Counts",
    )
    axes[1].set_xticklabels(["No", "Yes"], rotation=0)

    df["age"].value_counts().sort_index().plot(
        kind="bar", ax=axes[2], edgecolor="black"
    )
    axes[2].set(
        xlabel="Age Group",
        ylabel="Count",
        title="Age Distribution",
    )
    axes[2].tick_params(axis="x", rotation=45)

    fig.tight_layout()
    if show:
        plt.show()

