from pathlib import Path

import streamlit as st

from hospital_readmission_analysis.clustering import (
    CLUSTER_FEATURES,
    predict_patient_cluster,
)
from hospital_readmission_analysis.model_io import load_inference_model
from hospital_readmission_analysis.modeling import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    InferenceModel,
    prepare_inference_features,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "readmission_model.pkl"

FIELD_LABELS = {
    "time_in_hospital": "Days in hospital",
    "n_lab_procedures": "Lab tests during this visit",
    "n_procedures": "Other procedures during this visit",
    "n_medications": "Medications during this visit",
    "n_outpatient": "Prior outpatient visits",
    "n_inpatient": "Prior inpatient visits",
    "n_emergency": "Prior emergency visits",
    "age": "Patient age group",
    "medical_specialty": "Treating medical specialty",
    "diag_1": "Primary diagnosis category",
}

FIELD_HELP = {
    "time_in_hospital": "How many days the patient stayed in hospital.",
    "n_lab_procedures": "Number of lab tests recorded for this hospital visit.",
    "n_procedures": (
        "Number of non-lab medical procedures recorded for this visit."
    ),
    "n_medications": (
        "Count of medications associated with this visit; this is not a "
        "medication name or dose."
    ),
    "n_outpatient": (
        "Number of outpatient visits before this hospital visit. "
        "The dataset does not specify the lookback period."
    ),
    "n_inpatient": (
        "Number of earlier inpatient hospital visits. "
        "The dataset does not specify the lookback period."
    ),
    "n_emergency": (
        "Number of earlier emergency visits. "
        "The dataset does not specify the lookback period."
    ),
    "age": (
        "Select the patient's age band. For example, [70-80) represents "
        "ages 70 through 79; the exact age is not provided."
    ),
    "medical_specialty": (
        "Department or specialty associated with the visit. "
        "'Not recorded' means the source has no specialty value."
    ),
    "diag_1": (
        "The primary diagnosis group recorded for the visit. "
        "These are broad categories, not detailed diagnosis codes."
    ),
}

st.set_page_config(
    page_title="Hospital Readmission Inference",
    layout="centered",
)


def format_category(value: str) -> str:
    """Make source category codes easier to read without changing their values."""
    if value == "Missing":
        return "Not recorded"
    if value == "Other":
        return "Other (grouped category)"
    if value == "Family/GeneralPractice":
        return "Family / General Practice"
    if value == "InternalMedicine":
        return "Internal Medicine"
    if value == "Emergency/Trauma":
        return "Emergency / Trauma"
    if value.startswith("[") and value.endswith(")"):
        lower, upper = value[1:-1].split("-", maxsplit=1)
        return f"{lower}-{int(upper) - 1} years"
    return value


@st.cache_resource(show_spinner="Loading the trained model...")
def load_inference_model_cached(
    model_path: str,
    modified_time: float,
) -> InferenceModel:
    return load_inference_model(model_path)


def main() -> None:
    st.title("Hospital Readmission Risk Estimator")
    st.write(
        "Enter patient information to estimate readmission probability "
        "using the project's logistic regression model."
    )
    st.warning(
        "This is an educational analysis tool, not a medical device or "
        "clinical decision-making system."
    )

    if not MODEL_PATH.is_file():
        st.error(
            "The trained model was not found. Run "
            "`python train_model.py` first."
        )
        st.stop()

    try:
        model_bundle = load_inference_model_cached(
            str(MODEL_PATH),
            MODEL_PATH.stat().st_mtime,
        )
    except ValueError as error:
        st.error(str(error))
        st.stop()

    with st.form("patient_inference"):
        st.subheader("Patient information")
        st.caption("Click the ? icon beside a field for its definition.")
        input_values = {}

        st.markdown("**Hospital stay and prior utilization**")
        numeric_columns = st.columns(2)
        for index, feature in enumerate(NUMERIC_FEATURES):
            min_value, max_value = model_bundle.numeric_ranges[feature]
            with numeric_columns[index % 2]:
                input_values[feature] = st.number_input(
                    FIELD_LABELS[feature],
                    min_value=min_value,
                    max_value=max_value,
                    value=model_bundle.numeric_defaults[feature],
                    step=1,
                    help=(
                        f"{FIELD_HELP[feature]} "
                        f"Observed training-data range: "
                        f"{min_value} to {max_value}."
                    ),
                )

        st.markdown("**Patient details and diagnosis**")
        categorical_columns = st.columns(2)
        for index, feature in enumerate(CATEGORICAL_FEATURES):
            options = list(model_bundle.categorical_levels[feature])
            most_common = model_bundle.categorical_defaults[feature]
            with categorical_columns[index % 2]:
                input_values[feature] = st.selectbox(
                    FIELD_LABELS[feature],
                    options=options,
                    index=options.index(most_common),
                    format_func=format_category,
                    help=FIELD_HELP[feature],
                )

        submitted = st.form_submit_button(
            "Estimate readmission risk",
            type="primary",
            use_container_width=True,
        )

    st.subheader("All patient clusters")
    st.write(
        "Compare how the four K-Means groups differ. Readmission rate is "
        "the historical share of patients readmitted within each group."
    )
    cluster_rows = []
    for cluster_id in sorted(model_bundle.clustering.profiles):
        profile = model_bundle.clustering.profiles[cluster_id]
        cluster_rows.append({
            "Cluster": cluster_id,
            "Patients in group": model_bundle.clustering.cluster_sizes[cluster_id],
            "Historical readmission rate": (
                f"{model_bundle.clustering.readmission_rates[cluster_id]:.1%}"
            ),
            **{
                FIELD_LABELS[feature]: round(profile[feature], 1)
                for feature in CLUSTER_FEATURES
            },
        })
    st.dataframe(
        cluster_rows,
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Feature values are cluster averages. Cluster numbers are model "
        "labels, not rankings; the historical rate is not an individual "
        "patient's predicted probability."
    )

    if submitted:
        try:
            features = prepare_inference_features(
                input_values,
                model_bundle.feature_columns,
                model_bundle.categorical_levels,
            )
            probability_index = list(model_bundle.model.classes_).index(1)
            probability = float(
                model_bundle.model.predict_proba(features)[0][probability_index]
            )
            prediction = int(model_bundle.model.predict(features)[0])
        except ValueError as error:
            st.error(str(error))
            return

        st.subheader("Model estimate")
        st.metric("Estimated readmission probability", f"{probability:.1%}")
        if prediction == 1:
            st.warning(
                "The model classifies this input as readmitted "
                "at its default decision threshold."
            )
        else:
            st.success(
                "The model classifies this input as not readmitted "
                "at its default decision threshold."
            )
        st.caption(
            "The probability is a model estimate based on the training data; "
            "it should not be interpreted as a clinical assessment."
        )

        cluster_id = predict_patient_cluster(
            model_bundle.clustering,
            input_values,
        )
        st.subheader("Similar patient group")
        cluster_columns = st.columns(2)
        cluster_columns[0].metric("Assigned patient cluster", cluster_id)
        cluster_columns[1].metric(
            "Readmission rate in this group",
            f"{model_bundle.clustering.readmission_rates[cluster_id]:.1%}",
        )
        st.caption(
            "This is the historical readmission rate among training patients "
            "in this cluster, not an individual probability. Cluster numbers "
            "are algorithmic labels; the averages below describe the group."
        )
        cluster_profile = model_bundle.clustering.profiles[cluster_id]
        st.dataframe(
            {
                "Feature": [
                    FIELD_LABELS[feature] for feature in CLUSTER_FEATURES
                ],
                "Cluster average": [
                    round(cluster_profile[feature], 1)
                    for feature in CLUSTER_FEATURES
                ],
            },
            hide_index=True,
            width="stretch",
        )


if __name__ == "__main__":
    main()
