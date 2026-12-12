import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter


def plot_kaplan_meier(df: pd.DataFrame, show: bool = True) -> None:
    """Compare length-of-stay survival curves for both readmission groups."""
    durations_yes = df.loc[df["readmitted"] == 1, "time_in_hospital"]
    durations_no = df.loc[df["readmitted"] == 0, "time_in_hospital"]

    print(f"Readmitted group: {len(durations_yes)} patients")
    print(f"Not readmitted group: {len(durations_no)} patients")

    kmf = KaplanMeierFitter()
    ax = kmf.fit(durations_yes, label="Readmitted").plot_survival_function()
    kmf.fit(durations_no, label="Not Readmitted").plot_survival_function(ax=ax)
    ax.set(
        xlabel="Days in Hospital",
        ylabel="Proportion Still in Hospital",
        title="Kaplan-Meier Curves: Length of Stay by Readmission Status",
    )

    if show:
        plt.show()

