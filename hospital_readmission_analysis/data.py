from pathlib import Path

import pandas as pd


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the dataset and convert the readmission target to binary values."""
    df = pd.read_csv(csv_path)

    required_columns = {"readmitted", "time_in_hospital", "age",
                        "medical_specialty", "diag_1"}
    missing = sorted(required_columns.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df.copy()
    df["readmitted"] = df["readmitted"].str.strip().str.lower().map(
        {"yes": 1, "no": 0}
    )
    if df["readmitted"].isna().any():
        raise ValueError("The readmitted column must contain only 'yes' or 'no'")

    return df

