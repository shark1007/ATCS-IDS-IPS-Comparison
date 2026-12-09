
import json
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI-Driven IDS/IPS Comparison",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).resolve().parent
PROJECTS_DIR = APP_DIR.parent

CIC_PROJECT = PROJECTS_DIR / "ATCS-CIC-IDS2017"
UNSW_PROJECT = PROJECTS_DIR / "ATCS-CIC-UNSW-NB15"


# ============================================================
# 2. FILE CONFIGURATION
# ============================================================

DATASETS = {
    "CIC-IDS2017": {
        "project_path": CIC_PROJECT,
        "evaluation_files": [
            "random_forest_evaluation.json",
            "cicids2017_evaluation.json",
            "evaluation_results.json"
        ],
        "training_files": [
            "random_forest_training_summary.json",
            "training_summary.json"
        ],
        "simulation_files": [
            "ids_ips_simulation.json",
            "cicids2017_simulation.json",
            "simulation_results.json"
        ],
        "confusion_images": [
            "confusion_matrix.png"
        ],
        "roc_images": [
            "roc_curve.png"
        ],
        "prediction_csv_files": [
            "ids_ips_simulation.csv"
        ]
    },

    "CIC-UNSW-NB15": {
        "project_path": UNSW_PROJECT,
        "evaluation_files": [
            "random_forest_evaluation.json",
            "unsw_evaluation.json",
            "evaluation_results.json"
        ],
        "training_files": [
            "unsw_training_summary.json",
            "random_forest_training_summary.json",
            "training_summary.json"
        ],
        "simulation_files": [
            "unsw_ids_ips_simulation_summary.json",
            "ids_ips_simulation.json",
            "unsw_simulation.json",
            "simulation_results.json"
        ],
        "confusion_images": [
            "confusion_matrix.png",
            "unsw_confusion_matrix.png"
        ],
        "roc_images": [
            "roc_curve.png",
            "unsw_roc_curve.png"
        ],
        "prediction_csv_files": [
            "unsw_ids_ips_simulation_log.csv"
        ]
    }
}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def find_result_file(project_path, filenames):
    """
    Find a result file inside the project's results folder.
    """

    results_dir = project_path / "results"

    for filename in filenames:
        candidate = results_dir / filename

        if candidate.exists():
            return candidate

    return None


def load_json_file(file_path):
    """
    Load a JSON file safely.
    """

    if file_path is None:
        return None

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:
        st.warning(
            f"Unable to read {file_path.name}: {error}"
        )
        return None


def load_dataset(dataset_name):
    """
    Load training, evaluation and simulation results.
    """

    config = DATASETS[dataset_name]
    project_path = config["project_path"]

    evaluation_file = find_result_file(
        project_path,
        config["evaluation_files"]
    )

    training_file = find_result_file(
        project_path,
        config["training_files"]
    )

    simulation_file = find_result_file(
        project_path,
        config["simulation_files"]
    )

    confusion_image = find_result_file(
        project_path,
        config["confusion_images"]
    )

    roc_image = find_result_file(
        project_path,
        config["roc_images"]
    )

    prediction_csv = find_result_file(
        project_path,
        config["prediction_csv_files"]
    )

    return {
        "name": dataset_name,
        "project_path": project_path,
        "evaluation": load_json_file(evaluation_file),
        "training": load_json_file(training_file),
        "simulation": load_json_file(simulation_file),
        "evaluation_file": evaluation_file,
        "training_file": training_file,
        "simulation_file": simulation_file,
        "confusion_image": confusion_image,
        "roc_image": roc_image,
        "prediction_csv": prediction_csv
    }


def get_confusion_values(evaluation):
    """
    Support both confusion matrix formats:

    CIC-IDS2017:
        true_negative, false_positive,
        false_negative, true_positive

    CIC-UNSW-NB15:
        TN, FP, FN, TP
    """

    if not evaluation:
        return None

    matrix = evaluation.get("confusion_matrix", {})

    tn = matrix.get(
        "true_negative",
        matrix.get("TN")
    )

    fp = matrix.get(
        "false_positive",
        matrix.get("FP")
    )

    fn = matrix.get(
        "false_negative",
        matrix.get("FN")
    )

    tp = matrix.get(
        "true_positive",
        matrix.get("TP")
    )

    if any(value is None for value in [tn, fp, fn, tp]):
        return None

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def percentage(value):
    """
    Convert a decimal metric to percentage.
    """

    if value is None:
        return "N/A"

    return f"{float(value) * 100:.2f}%"


def metric_value(data, key):
    """
    Safely retrieve an evaluation metric.
    """

    if not data:
        return None

    value = data.get(key)

    if value is None:
        return None

    return float(value)


def display_metric_card(label, value, help_text=None):
    """
    Display a metric card.
    """

    if value is None:
        st.metric(label, "N/A", help=help_text)
    else:
        st.metric(
            label,
            percentage(value),
            help=help_text
        )


def get_traffic_count(simulation, section, key):
    """
    Safely retrieve traffic counts from simulation JSON.
    """

    if not simulation:
        return None

    return simulation.get(
        section, {}
    ).get(key)


def create_confusion_matrix_chart(confusion, dataset_name):
    """
    Create an interactive confusion matrix.
    """

    z = [
        [confusion["TN"], confusion["FP"]],
        [confusion["FN"], confusion["TP"]]
    ]

    labels = [
        ["TN", "FP"],
        ["FN", "TP"]
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Benign", "Predicted Malicious"],
            y=["Actual Benign", "Actual Malicious"],
            colorscale="Blues",
            text=[
                [
                    f"{labels[0][0]}<br>{z[0][0]:,}",
                    f"{labels[0][1]}<br>{z[0][1]:,}"
                ],
                [
                    f"{labels[1][0]}<br>{z[1][0]:,}",
                    f"{labels[1][1]}<br>{z[1][1]:,}"
                ]
            ],
            texttemplate="%{text}",
            textfont={"size": 15},
            hovertemplate=(
                "%{y}<br>"
                "%{x}<br>"
                "Records: %{z:,}"
                "<extra></extra>"
            ),
            showscale=True
        )
    )

    fig.update_layout(
        title=f"{dataset_name} - Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        height=430
    )

    return fig


def create_simulation_chart(simulation, dataset_name):
    """
    Create an IDS/IPS action chart.
    """

    if not simulation:
        return None

    actions = simulation.get("ids_ips_actions", {})

    allow = actions.get("allow")
    blocked = actions.get("simulated_block")

    if allow is None or blocked is None:
        return None

    df = pd.DataFrame({
        "Action": ["ALLOW", "SIMULATED_BLOCK"],
        "Records": [allow, blocked]
    })

    fig = px.bar(
        df,
        x="Action",
        y="Records",
        color="Action",
        text="Records",
        title=f"{dataset_name} - IDS/IPS Actions",
        color_discrete_map={
            "ALLOW": "#16A34A",
            "SIMULATED_BLOCK": "#D97706"
        }
    )

    fig.update_traces(
        texttemplate="%{text:,}",
        textposition="outside"
    )

    fig.update_layout(
        height=400,
        showlegend=False,
        yaxis_title="Number of Records",
        xaxis_title=""
    )

    return fig


# ============================================================
# 4. LOAD BOTH DATASETS
# ============================================================

@st.cache_data
def load_all_datasets():
    return {
        name: load_dataset(name)
        for name in DATASETS
    }


data = load_all_datasets()

cic = data["CIC-IDS2017"]
unsw = data["CIC-UNSW-NB15"]

# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.title("🛡️ IDS/IPS Dashboard")

st.sidebar.caption(
    "AI-Driven Intrusion Detection and Prevention System"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Performance Comparison",
        "CIC-IDS2017 Results",
        "CIC-UNSW-NB15 Results",
        "IDS/IPS Simulation",
        "Detailed Information",
        "Export Reports"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Dataset Status")

for dataset_name, dataset in data.items():

    evaluation_available = dataset["evaluation"] is not None
    simulation_available = dataset["simulation"] is not None

    st.sidebar.write(f"**{dataset_name}**")

    st.sidebar.write(
        "Evaluation: "
        + ("✅ Available" if evaluation_available else "❌ Missing")
    )

    st.sidebar.write(
        "Simulation: "
        + ("✅ Available" if simulation_available else "❌ Missing")
    )

st.sidebar.divider()

st.sidebar.caption(
    "Results are loaded from the original project folders. "
    "The dashboard does not retrain models."
)


# ============================================================
# 6. DASHBOARD HEADER
# ============================================================

st.title("🛡️ AI-Driven IDS/IPS Comparison Dashboard")

st.markdown(
    """
    Compare the performance of Random Forest intrusion detection
    models trained and evaluated using two network traffic datasets:
    **CIC-IDS2017** and **CIC-UNSW-NB15**.
    """
)

st.caption(
    "Offline machine learning evaluation and IDS/IPS simulation dashboard"
)

st.divider()


# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.header("Overall Overview")

    if cic["evaluation"] is None or unsw["evaluation"] is None:
        st.warning(
            "One or more evaluation JSON files are missing. "
            "Check the project results folders."
        )

    # Dataset overview cards
    col1, col2 = st.columns(2)

    for col, dataset in [(col1, cic), (col2, unsw)]:

        with col:

            evaluation = dataset["evaluation"]
            training = dataset["training"]

            st.subheader(dataset["name"])

            if evaluation:

                accuracy = metric_value(
                    evaluation, "accuracy"
                )

                st.metric(
                    "Accuracy",
                    percentage(accuracy)
                )

                st.metric(
                    "Testing Records",
                    f"{evaluation.get('testing_records', 0):,}"
                )

                feature_count = (
                    evaluation.get("number_of_features")
                    or training.get("number_of_features")
                )

                st.metric(
                    "Features",
                    feature_count if feature_count is not None else "N/A"
                )

            else:
                st.error("Evaluation results unavailable.")

            if training:
                training_records = training.get(
                    "training_rows",
                    training.get("training_records")
                )

                if training_records is not None:
                    st.caption(
                        f"Training records: {training_records:,}"
                    )
                else:
                    st.caption("Training summary available")

    st.divider()

    st.subheader("Model Performance Summary")

    performance_rows = []

    for dataset in data.values():

        evaluation = dataset["evaluation"]

        if not evaluation:
            continue

        performance_rows.append({
            "Dataset": dataset["name"],
            "Accuracy": percentage(evaluation.get("accuracy")),
            "Precision": percentage(evaluation.get("precision")),
            "Recall": percentage(evaluation.get("recall")),
            "F1-score": percentage(evaluation.get("f1_score")),
            "ROC-AUC": percentage(evaluation.get("roc_auc")),
            "FPR": percentage(evaluation.get("false_positive_rate")),
            "FNR": percentage(evaluation.get("false_negative_rate"))
        })

    if performance_rows:
        st.dataframe(
            pd.DataFrame(performance_rows),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("IDS/IPS Simulation Summary")

    simulation_rows = []

    for dataset in data.values():

        simulation = dataset["simulation"]

        if not simulation:
            continue

        actions = simulation.get("ids_ips_actions", {})

        simulation_rows.append({
            "Dataset": dataset["name"],
            "Total Records": simulation.get("total_records", 0),
            "ALLOW": actions.get("allow", 0),
            "SIMULATED_BLOCK": actions.get("simulated_block", 0),
            "Processing Time (seconds)": simulation.get(
                "processing_time_seconds", "N/A"
            )
        })

    if simulation_rows:

        st.dataframe(
            pd.DataFrame(simulation_rows),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No simulation results are currently available.")

    st.info(
        "ALLOW and SIMULATED_BLOCK represent simulated decisions "
        "based on model predictions. No live network traffic "
        "or firewall rules are modified."
    )


# ============================================================
# 8. PERFORMANCE COMPARISON
# ============================================================

elif page == "Performance Comparison":

    st.header("Model Performance Comparison")

    st.write(
        "Compare the evaluation metrics of both Random Forest models."
    )

    metric_options = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1-score": "f1_score",
        "ROC-AUC": "roc_auc",
        "False Positive Rate": "false_positive_rate",
        "False Negative Rate": "false_negative_rate",
        "Specificity": "specificity"
    }

    selected_metric = st.selectbox(
        "Select Performance Metric",
        list(metric_options.keys())
    )

    metric_key = metric_options[selected_metric]

    chart_data = []

    for dataset in data.values():

        evaluation = dataset["evaluation"]

        if not evaluation:
            continue

        value = metric_value(evaluation, metric_key)

        if value is not None:

            chart_data.append({
                "Dataset": dataset["name"],
                "Metric": selected_metric,
                "Value": value * 100
            })

    if chart_data:

        df = pd.DataFrame(chart_data)

        fig = px.bar(
            df,
            x="Dataset",
            y="Value",
            color="Dataset",
            text="Value",
            title=f"{selected_metric} Comparison",
            range_y=[
                0,
                max(100, max(row["Value"] for row in chart_data) * 1.1)
            ]
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig.update_layout(
            yaxis_title="Percentage (%)",
            xaxis_title="Dataset",
            height=450,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning("No metric data available.")

    st.divider()

    st.subheader("Complete Performance Metrics")

    metric_rows = []

    for dataset in data.values():

        evaluation = dataset["evaluation"]

        if not evaluation:
            continue

        metric_rows.append({
            "Dataset": dataset["name"],
            "Accuracy (%)": round(evaluation["accuracy"] * 100, 4),
            "Precision (%)": round(evaluation["precision"] * 100, 4),
            "Recall (%)": round(evaluation["recall"] * 100, 4),
            "F1-score (%)": round(evaluation["f1_score"] * 100, 4),
            "ROC-AUC (%)": round(evaluation["roc_auc"] * 100, 4),
            "FPR (%)": round(
                evaluation["false_positive_rate"] * 100, 4
            ),
            "FNR (%)": round(
                evaluation["false_negative_rate"] * 100, 4
            ),
            "Specificity (%)": round(
                evaluation["specificity"] * 100, 4
            )
        })

    if metric_rows:

        st.dataframe(
            pd.DataFrame(metric_rows),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Note: The two datasets have different traffic distributions, "
        "feature sets and preprocessing procedures. Results should be "
        "interpreted as separate benchmark evaluations."
    )


# ============================================================
# 9. CIC-IDS2017 RESULTS
# ============================================================

elif page == "CIC-IDS2017 Results":

    st.header("CIC-IDS2017 Evaluation Results")

    evaluation = cic["evaluation"]
    training = cic["training"]

    if not evaluation:
        st.error(
            "CIC-IDS2017 evaluation JSON was not found."
        )

    else:

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            display_metric_card(
                "Accuracy",
                evaluation.get("accuracy")
            )

        with col2:
            display_metric_card(
                "Precision",
                evaluation.get("precision")
            )

        with col3:
            display_metric_card(
                "Recall",
                evaluation.get("recall")
            )

        with col4:
            display_metric_card(
                "F1-score",
                evaluation.get("f1_score")
            )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            display_metric_card(
                "ROC-AUC",
                evaluation.get("roc_auc")
            )

        with col2:
            display_metric_card(
                "False Positive Rate",
                evaluation.get("false_positive_rate")
            )

        with col3:
            display_metric_card(
                "False Negative Rate",
                evaluation.get("false_negative_rate")
            )

        with col4:
            display_metric_card(
                "Specificity",
                evaluation.get("specificity")
            )

        st.divider()

        st.subheader("Dataset and Model Information")

        info1, info2, info3 = st.columns(3)

        with info1:
            st.metric(
                "Testing Records",
                f"{evaluation.get('testing_records', 0):,}"
            )

        with info2:
            st.metric(
                "Features",
                evaluation.get("number_of_features", "N/A")
            )

        with info3:
            if training:
                st.metric(
                    "Training Records",
                    f"{training.get('training_rows', 0):,}"
                )
            else:
                st.metric("Training Records", "N/A")

        st.divider()

        st.subheader("Confusion Matrix")

        confusion = get_confusion_values(evaluation)

        if confusion:

            fig = create_confusion_matrix_chart(
                confusion,
                "CIC-IDS2017"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                f"TN: {confusion['TN']:,} | "
                f"FP: {confusion['FP']:,} | "
                f"FN: {confusion['FN']:,} | "
                f"TP: {confusion['TP']:,}"
            )

        else:
            st.warning("Confusion matrix data is unavailable.")

        st.divider()

        st.subheader("ROC Curve")

        if cic["roc_image"]:

            st.image(
                str(cic["roc_image"]),
                caption="CIC-IDS2017 Random Forest ROC Curve",
                use_container_width=True
            )

        else:
            st.info(
                "ROC curve image was not found in the results folder."
            )

        st.divider()

        st.subheader("Training Configuration")

        if training:

            st.write(
                f"Training time: "
                f"{training.get('training_time_seconds', 'N/A')} seconds"
            )

            st.write(
                f"Scikit-learn version: "
                f"{training.get('scikit_learn_version', 'N/A')}"
            )

            parameters = training.get("parameters", {})

            if parameters:
                st.json(parameters)

        else:
            st.info("Training summary was not found.")


# ============================================================
# 10. CIC-UNSW-NB15 RESULTS
# ============================================================

elif page == "CIC-UNSW-NB15 Results":

    st.header("CIC-UNSW-NB15 Evaluation Results")

    evaluation = unsw["evaluation"]
    training = unsw["training"]

    if not evaluation:
        st.error(
            "CIC-UNSW-NB15 evaluation JSON was not found."
        )

    else:

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            display_metric_card(
                "Accuracy",
                evaluation.get("accuracy")
            )

        with col2:
            display_metric_card(
                "Precision",
                evaluation.get("precision")
            )

        with col3:
            display_metric_card(
                "Recall",
                evaluation.get("recall")
            )

        with col4:
            display_metric_card(
                "F1-score",
                evaluation.get("f1_score")
            )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            display_metric_card(
                "ROC-AUC",
                evaluation.get("roc_auc")
            )

        with col2:
            display_metric_card(
                "False Positive Rate",
                evaluation.get("false_positive_rate")
            )

        with col3:
            display_metric_card(
                "False Negative Rate",
                evaluation.get("false_negative_rate")
            )

        with col4:
            display_metric_card(
                "Specificity",
                evaluation.get("specificity")
            )

        st.divider()

        st.subheader("Dataset and Model Information")

        info1, info2, info3 = st.columns(3)

        with info1:
            st.metric(
                "Testing Records",
                f"{evaluation.get('testing_records', 0):,}"
            )

        with info2:
            feature_count = (
                evaluation.get("number_of_features")
                or training.get("number_of_features")
                if training else evaluation.get("number_of_features")
            )

            st.metric(
                "Features",
                feature_count if feature_count is not None else "N/A"
            )

        with info3:
            training_records = (
                training.get(
                    "training_rows",
                    training.get("training_records")
                )
                if training else None
            )

            st.metric(
                "Training Records",
                f"{training_records:,}"
                if training_records is not None
                else "N/A"
            )

        st.divider()

        st.subheader("Confusion Matrix")

        confusion = get_confusion_values(evaluation)

        if confusion:

            fig = create_confusion_matrix_chart(
                confusion,
                "CIC-UNSW-NB15"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                f"TN: {confusion['TN']:,} | "
                f"FP: {confusion['FP']:,} | "
                f"FN: {confusion['FN']:,} | "
                f"TP: {confusion['TP']:,}"
            )

        else:
            st.warning("Confusion matrix data is unavailable.")

        st.divider()

        st.subheader("ROC Curve")

        if unsw["roc_image"]:

            st.image(
                str(unsw["roc_image"]),
                caption="CIC-UNSW-NB15 Random Forest ROC Curve",
                use_container_width=True
            )

        else:
            st.info(
                "ROC curve image was not found in the results folder. "
                "The evaluation metrics are still available."
            )

        st.divider()

        st.subheader("Training Configuration")

        if training:

            parameters = training.get("parameters", {})

            if parameters:
                st.json(parameters)

            st.write(
                f"Training time: "
                f"{training.get('training_time_seconds', 'N/A')} seconds"
            )

        else:
            st.info("Training summary was not found.")


# ============================================================
# 11. IDS/IPS SIMULATION
# ============================================================

elif page == "IDS/IPS Simulation":

    st.header("IDS/IPS Simulation Results")

    st.write(
        "View the offline simulation results for both datasets."
    )

    for dataset in data.values():

        st.subheader(dataset["name"])

        simulation = dataset["simulation"]

        if not simulation:

            st.warning(
                f"Simulation results for {dataset['name']} "
                "were not found."
            )

            continue

        actions = simulation.get("ids_ips_actions", {})
        actual = simulation.get("actual_traffic", {})
        predicted = simulation.get("predicted_traffic", {})

        total_records = simulation.get("total_records", 0)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Records",
                f"{total_records:,}"
            )

        with col2:
            st.metric(
                "ALLOW",
                f"{actions.get('allow', 0):,}"
            )

        with col3:
            st.metric(
                "SIMULATED_BLOCK",
                f"{actions.get('simulated_block', 0):,}"
            )

        fig = create_simulation_chart(
            simulation,
            dataset["name"]
        )

        if fig:
            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("**Actual vs Predicted Traffic**")

        traffic_df = pd.DataFrame([
            {
                "Traffic Type": "Benign",
                "Actual": actual.get("benign", 0),
                "Predicted": predicted.get("benign", 0)
            },
            {
                "Traffic Type": "Malicious",
                "Actual": actual.get("malicious", 0),
                "Predicted": predicted.get("malicious", 0)
            }
        ])

        st.dataframe(
            traffic_df,
            use_container_width=True,
            hide_index=True
        )

        confusion = get_confusion_values(simulation)

        if confusion:

            with st.expander("View Simulation Confusion Matrix"):

                cm_fig = create_confusion_matrix_chart(
                    confusion,
                    dataset["name"]
                )

                st.plotly_chart(
                    cm_fig,
                    use_container_width=True
                )

        processing_time = simulation.get(
            "processing_time_seconds"
        )

        if processing_time is not None:

            st.metric(
                "Processing Time",
                f"{processing_time:.4f} seconds"
            )

        st.caption(
            f"Detection threshold: "
            f"{simulation.get('detection_threshold', 'N/A')}"
        )

        st.divider()

    st.info(
        "These are offline simulations using saved testing-set "
        "predictions. SIMULATED_BLOCK does not represent actual "
        "firewall enforcement."
    )


# ============================================================
# 12. DETAILED INFORMATION
# ============================================================

elif page == "Detailed Information":

    st.header("Detailed Project Information")

    selected_dataset = st.selectbox(
        "Select Dataset",
        list(data.keys())
    )

    dataset = data[selected_dataset]

    st.subheader("Project Directory")

    st.code(
        str(dataset["project_path"]),
        language="text"
    )

    st.subheader("Available Result Files")

    file_status = []

    file_items = {
        "Training Summary": dataset["training_file"],
        "Evaluation Results": dataset["evaluation_file"],
        "Simulation Results": dataset["simulation_file"],
        "Confusion Matrix Image": dataset["confusion_image"],
        "ROC Curve Image": dataset["roc_image"],
        "Simulation Prediction CSV": dataset["prediction_csv"]
    }

    for name, file_path in file_items.items():

        file_status.append({
            "File": name,
            "Status": "Available" if file_path else "Not Found",
            "Path": str(file_path) if file_path else "N/A"
        })

    st.dataframe(
        pd.DataFrame(file_status),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Training Summary JSON")

    if dataset["training"]:
        st.json(dataset["training"])
    else:
        st.warning("Training summary unavailable.")

    st.subheader("Evaluation JSON")

    if dataset["evaluation"]:
        st.json(dataset["evaluation"])
    else:
        st.warning("Evaluation results unavailable.")

    st.subheader("Simulation JSON")

    if dataset["simulation"]:
        st.json(dataset["simulation"])
    else:
        st.warning("Simulation results unavailable.")


# ============================================================
# 13. EXPORT REPORTS
# ============================================================

elif page == "Export Reports":

    st.header("Export Comparison Reports")

    st.write(
        "Download the combined evaluation and simulation "
        "results for both datasets."
    )

    combined_report = {}

    for dataset_name, dataset in data.items():

        combined_report[dataset_name] = {
            "training": dataset["training"],
            "evaluation": dataset["evaluation"],
            "simulation": dataset["simulation"]
        }

    json_data = json.dumps(
        combined_report,
        indent=4
    )

    st.download_button(
        label="Download Combined JSON Report",
        data=json_data,
        file_name="ids_ips_comparison_report.json",
        mime="application/json",
        use_container_width=True
    )

    st.divider()

    st.subheader("Download Performance Comparison CSV")

    csv_rows = []

    for dataset_name, dataset in data.items():

        evaluation = dataset["evaluation"]

        if not evaluation:
            continue

        simulation = dataset["simulation"] or {}
        actions = simulation.get("ids_ips_actions", {})

        csv_rows.append({
            "Dataset": dataset_name,
            "Model": evaluation.get("model", "Random Forest"),
            "Testing Records": evaluation.get("testing_records"),
            "Features": evaluation.get("number_of_features"),
            "Accuracy": evaluation.get("accuracy"),
            "Precision": evaluation.get("precision"),
            "Recall": evaluation.get("recall"),
            "F1-score": evaluation.get("f1_score"),
            "ROC-AUC": evaluation.get("roc_auc"),
            "False Positive Rate": evaluation.get(
                "false_positive_rate"
            ),
            "False Negative Rate": evaluation.get(
                "false_negative_rate"
            ),
            "Specificity": evaluation.get("specificity"),
            "ALLOW": actions.get("allow"),
            "SIMULATED_BLOCK": actions.get("simulated_block")
        })

    if csv_rows:

        comparison_df = pd.DataFrame(csv_rows)

        csv_buffer = io.StringIO()

        comparison_df.to_csv(
            csv_buffer,
            index=False
        )

        st.download_button(
            label="Download Comparison CSV",
            data=csv_buffer.getvalue(),
            file_name="ids_ips_performance_comparison.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("No evaluation results available for export.")

    st.divider()

    st.subheader("Individual Simulation Prediction CSV")

    for dataset in data.values():

        prediction_file = dataset["prediction_csv"]

        if prediction_file:

            with prediction_file.open("rb") as file:

                st.download_button(
                    label=f"Download {dataset['name']} Predictions",
                    data=file.read(),
                    file_name=prediction_file.name,
                    mime="text/csv",
                    key=f"download_{dataset['name']}",
                    use_container_width=True
                )

        else:

            st.caption(
                f"{dataset['name']}: Individual prediction CSV unavailable."
            )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "AI-Driven Intrusion Detection and Prevention System | "
    "Random Forest | CIC-IDS2017 & CIC-UNSW-NB15"
)

st.caption(
    "This dashboard presents offline model evaluation and "
    "simulated IDS/IPS actions. It does not monitor or block "
    "live network traffic."
)
