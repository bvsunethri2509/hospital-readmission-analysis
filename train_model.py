from pathlib import Path

from hospital_readmission_analysis.data import load_data
from hospital_readmission_analysis.model_io import save_inference_model
from hospital_readmission_analysis.modeling import fit_inference_model


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "hospital_readmissions.csv"
MODEL_PATH = PROJECT_ROOT / "readmission_model.pkl"


def main() -> None:
    df = load_data(DATA_PATH)
    inference_model = fit_inference_model(df)
    save_inference_model(inference_model, MODEL_PATH)
    print(f"Trained using {len(df):,} records.")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
