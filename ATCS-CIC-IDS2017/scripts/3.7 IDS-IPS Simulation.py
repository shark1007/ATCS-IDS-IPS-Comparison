
import csv
import hashlib
import json
import time
import warnings

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from sklearn.exceptions import InconsistentVersionWarning


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent

PROCESSED_DIR = PROJECT / "dataset" / "processed"
MODEL_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "random_forest_baseline.joblib"

X_TEST_FILE = PROCESSED_DIR / "X_test.npy"
Y_TEST_FILE = PROCESSED_DIR / "y_test.npy"

FEATURE_NAMES_FILE = (
    MODEL_DIR / "random_forest_feature_names.pkl"
)

DATASET_FEATURE_NAMES_FILE = (
    PROCESSED_DIR / "feature_names.pkl"
)

DATASET_MANIFEST_FILE = (
    PROCESSED_DIR / "prepared_dataset.json"
)

EVALUATION_PREDICTIONS_FILE = (
    RESULTS_DIR / "y_pred.npy"
)

EVALUATION_SCORES_FILE = (
    RESULTS_DIR / "y_score.npy"
)

SIMULATION_JSON_FILE = (
    RESULTS_DIR / "ids_ips_simulation.json"
)

SIMULATION_CSV_FILE = (
    RESULTS_DIR / "ids_ips_simulation.csv"
)

DETECTION_THRESHOLD = 0.5
CHUNK_SIZE = 25000


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

print("=" * 65)
print("STAGE 3.7 - CIC-IDS2017 IDS/IPS SIMULATION")
print("=" * 65)

required_files = [
    MODEL_FILE,
    X_TEST_FILE,
    Y_TEST_FILE,
    FEATURE_NAMES_FILE,
    DATASET_FEATURE_NAMES_FILE,
    DATASET_MANIFEST_FILE,
    EVALUATION_PREDICTIONS_FILE,
    EVALUATION_SCORES_FILE,
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found: {file}\n"
            "Please complete Stage 3.4, Stage 3.5 "
            "and Stage 3.6 first."
        )

print("\nAll required files are available.")


# ============================================================
# 3. LOAD AND VALIDATE TRAINED MODEL
# ============================================================

print("\nLoading trained Random Forest model...")

with warnings.catch_warnings():
    warnings.simplefilter("error", InconsistentVersionWarning)

    try:
        model = joblib.load(MODEL_FILE)

    except InconsistentVersionWarning as error:
        raise ValueError(
            "The model was saved with a different "
            "scikit-learn version. Install requirements.txt "
            "and rerun Stage 3.5."
        ) from error

print("Model loaded successfully!")


# ============================================================
# 4. LOAD DATASET MANIFEST AND VALIDATE MODEL
# ============================================================

print("\nValidating dataset and model information...")

manifest = json.loads(
    DATASET_MANIFEST_FILE.read_text(encoding="utf-8")
)

dataset_id = manifest["dataset_id"]

if getattr(model, "cicids_dataset_id_", None) != dataset_id:
    raise ValueError(
        "The trained model does not match the prepared "
        "CIC-IDS2017 dataset. Rerun Stage 3.5."
    )

model_feature_names = joblib.load(FEATURE_NAMES_FILE)

dataset_feature_names = joblib.load(
    DATASET_FEATURE_NAMES_FILE
)

if (
    model_feature_names != manifest["feature_names"]
    or model_feature_names != dataset_feature_names
):
    raise ValueError(
        "The model and prepared dataset have different "
        "feature names or feature order."
    )

if len(model_feature_names) != model.n_features_in_:
    raise ValueError(
        "The model feature count does not match "
        "the saved feature names."
    )

if not np.array_equal(model.classes_, [0, 1]):
    raise ValueError(
        "The model must support binary classes: "
        "0 (Benign) and 1 (Malicious)."
    )

print("Dataset and model validation passed!")


# ============================================================
# 5. LOAD AND VALIDATE TESTING DATA
# ============================================================

print("\nLoading testing dataset...")

X_test = np.load(
    X_TEST_FILE,
    mmap_mode="r"
)

y_test = np.load(Y_TEST_FILE)

# Verify prepared dataset integrity
for path in (X_TEST_FILE, Y_TEST_FILE):

    with path.open("rb") as array_file:
        actual_digest = hashlib.file_digest(
            array_file,
            "sha256"
        ).hexdigest()

    expected_digest = manifest["array_sha256"].get(
        path.name
    )

    if actual_digest != expected_digest:
        raise ValueError(
            f"{path.name} differs from the prepared dataset. "
            "Rerun Stage 3.4."
        )

if X_test.ndim != 2 or y_test.ndim != 1:
    raise ValueError(
        "Expected 2-dimensional testing features "
        "and 1-dimensional testing labels."
    )

if X_test.shape[0] != len(y_test):
    raise ValueError(
        "Testing features and labels have different row counts."
    )

if X_test.shape[1] != model.n_features_in_:
    raise ValueError(
        "Testing feature count does not match the trained model."
    )

if not np.array_equal(np.unique(y_test), [0, 1]):
    raise ValueError(
        "Testing dataset must contain both classes: "
        "0 (Benign) and 1 (Malicious)."
    )

number_of_records = X_test.shape[0]

print("Testing dataset validation passed!")
print(f"Testing records: {number_of_records:,}")
print(f"Number of features: {X_test.shape[1]}")


# ============================================================
# 6. LOAD STAGE 3.6 EVALUATION PREDICTIONS
# ============================================================

print("\nLoading Stage 3.6 evaluation predictions...")

evaluation_predictions = np.load(
    EVALUATION_PREDICTIONS_FILE
)

evaluation_scores = np.load(
    EVALUATION_SCORES_FILE
)

if evaluation_predictions.ndim != 1:
    raise ValueError(
        "Stage 3.6 predictions must be a 1-dimensional array."
    )

if evaluation_scores.ndim != 1:
    raise ValueError(
        "Stage 3.6 prediction scores must be a 1-dimensional array."
    )

if (
    len(evaluation_predictions) != number_of_records
    or len(evaluation_scores) != number_of_records
):
    raise ValueError(
        "Stage 3.6 prediction arrays do not match "
        "the testing dataset size."
    )

if not np.isin(evaluation_predictions, [0, 1]).all():
    raise ValueError(
        "Evaluation predictions contain invalid class labels."
    )

if (
    not np.isfinite(evaluation_scores).all()
    or np.any(evaluation_scores < 0)
    or np.any(evaluation_scores > 1)
):
    raise ValueError(
        "Evaluation prediction scores must be finite "
        "probabilities between 0 and 1."
    )

print("Stage 3.6 prediction files validated!")


# ============================================================
# 7. RUN RANDOM FOREST PREDICTION
# ============================================================

print("\nStarting IDS/IPS traffic processing...")

y_pred = np.empty(
    number_of_records,
    dtype=np.int8
)

y_score = np.empty(
    number_of_records,
    dtype=np.float32
)

start_time = time.perf_counter()

for start in range(0, number_of_records, CHUNK_SIZE):

    end = min(
        start + CHUNK_SIZE,
        number_of_records
    )

    X_batch = np.asarray(
        X_test[start:end],
        dtype=np.float32
    )

    probabilities = model.predict_proba(X_batch)

    predicted_classes = np.argmax(
        probabilities,
        axis=1
    )

    y_pred[start:end] = model.classes_[
        predicted_classes
    ].astype(np.int8)

    # Class 1 represents malicious traffic.
    y_score[start:end] = probabilities[:, 1]

    print(
        f"Processed {end:,} / {number_of_records:,} records"
    )

prediction_time = time.perf_counter() - start_time

print("\nTraffic prediction completed!")


# ============================================================
# 8. VERIFY PREDICTIONS AGAINST STAGE 3.6
# ============================================================

print("\nChecking consistency with Stage 3.6...")

if not np.array_equal(y_pred, evaluation_predictions):
    raise ValueError(
        "The predictions generated in Stage 3.7 do not match "
        "Stage 3.6. Check that the same model, test data and "
        "environment are being used."
    )

print(
    "Prediction consistency verified. "
    "Stage 3.7 predictions match Stage 3.6."
)


# ============================================================
# 9. SIMULATE IDS/IPS ACTIONS
# ============================================================

print("\nSimulating IDS/IPS actions...")

simulation_start = time.perf_counter()

# Predicted benign traffic: ALLOW
# Predicted malicious traffic: SIMULATED_BLOCK

actions = np.where(
    y_pred == 1,
    "SIMULATED_BLOCK",
    "ALLOW"
)

simulation_time = (
    time.perf_counter() - simulation_start
)

total_processing_time = (
    prediction_time + simulation_time
)

print("IDS/IPS action assignment completed!")


# ============================================================
# 10. CALCULATE TRAFFIC STATISTICS
# ============================================================

print("\nCalculating traffic statistics...")

# Actual traffic distribution
actual_benign = int(np.sum(y_test == 0))
actual_malicious = int(np.sum(y_test == 1))

# Predicted traffic distribution
predicted_benign = int(np.sum(y_pred == 0))
predicted_malicious = int(np.sum(y_pred == 1))

# IDS/IPS actions
allow_count = int(np.sum(actions == "ALLOW"))

simulated_block_count = int(
    np.sum(actions == "SIMULATED_BLOCK")
)

# Confusion matrix values
true_negative = int(
    np.sum((y_test == 0) & (y_pred == 0))
)

false_positive = int(
    np.sum((y_test == 0) & (y_pred == 1))
)

false_negative = int(
    np.sum((y_test == 1) & (y_pred == 0))
)

true_positive = int(
    np.sum((y_test == 1) & (y_pred == 1))
)


# ============================================================
# 11. GENERATE SIMULATION SUMMARY
# ============================================================

simulation_date = datetime.now().astimezone().isoformat(
    timespec="seconds"
)

results = {

    "dataset": "CIC-IDS2017",

    "dataset_id": dataset_id,

    "model": "Random Forest",

    "simulation_type": "Offline IDS/IPS Simulation",

    "simulation_date": simulation_date,

    "total_records": int(number_of_records),

    "number_of_features": int(X_test.shape[1]),

    "detection_threshold": DETECTION_THRESHOLD,

    "prediction_method": (
        "Random Forest predict_proba with argmax "
        "for binary classification"
    ),

    "processing_time_seconds": round(
        total_processing_time,
        4
    ),

    "prediction_time_seconds": round(
        prediction_time,
        4
    ),

    "action_assignment_time_seconds": round(
        simulation_time,
        4
    ),

    "actual_traffic": {

        "benign": actual_benign,

        "malicious": actual_malicious

    },

    "predicted_traffic": {

        "benign": predicted_benign,

        "malicious": predicted_malicious

    },

    "ids_ips_actions": {

        "allow": allow_count,

        "simulated_block": simulated_block_count

    },

    "confusion_matrix": {

        "true_negative": true_negative,

        "false_positive": false_positive,

        "false_negative": false_negative,

        "true_positive": true_positive

    },

    "prediction_consistent_with_stage_3_6": True,

    "simulation_note": (
        "Offline simulation using the CIC-IDS2017 testing dataset. "
        "ALLOW and SIMULATED_BLOCK are simulated actions only. "
        "No live network traffic or firewall rules are modified."
    )

}


# ============================================================
# 12. SAVE INDIVIDUAL TRAFFIC PREDICTIONS
# ============================================================

print("\nSaving individual traffic predictions...")

with SIMULATION_CSV_FILE.open(
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "record_index",
        "actual_label",
        "actual_traffic",
        "predicted_label",
        "predicted_traffic",
        "malicious_probability",
        "ids_ips_action"
    ])

    for index in range(number_of_records):

        actual_label = int(y_test[index])
        predicted_label = int(y_pred[index])

        actual_traffic = (
            "Malicious" if actual_label == 1
            else "Benign"
        )

        predicted_traffic = (
            "Malicious" if predicted_label == 1
            else "Benign"
        )

        writer.writerow([
            index,
            actual_label,
            actual_traffic,
            predicted_label,
            predicted_traffic,
            float(y_score[index]),
            actions[index]
        ])


# ============================================================
# 13. SAVE SIMULATION RESULTS
# ============================================================

with SIMULATION_JSON_FILE.open(
    "w",
    encoding="utf-8"
) as json_file:

    json.dump(
        results,
        json_file,
        indent=4
    )


# ============================================================
# 14. DISPLAY SIMULATION RESULTS
# ============================================================

print("\n" + "=" * 65)
print("CIC-IDS2017 IDS/IPS SIMULATION RESULTS")
print("=" * 65)

print(f"Dataset: {results['dataset']}")
print(f"Model: {results['model']}")
print(f"Total records: {number_of_records:,}")

print("\nActual Traffic:")
print(f"Benign:    {actual_benign:,}")
print(f"Malicious: {actual_malicious:,}")

print("\nPredicted Traffic:")
print(f"Benign:    {predicted_benign:,}")
print(f"Malicious: {predicted_malicious:,}")

print("\nIDS/IPS Actions:")
print(f"ALLOW:           {allow_count:,}")
print(f"SIMULATED_BLOCK: {simulated_block_count:,}")

print("\nConfusion Matrix:")
print(f"True Negative:  {true_negative:,}")
print(f"False Positive: {false_positive:,}")
print(f"False Negative: {false_negative:,}")
print(f"True Positive:  {true_positive:,}")

print("\nProcessing Time:")
print(f"Prediction:       {prediction_time:.4f} seconds")
print(f"Action assignment: {simulation_time:.4f} seconds")
print(f"Total:            {total_processing_time:.4f} seconds")

print("\nGenerated Files:")
print(f"- {SIMULATION_JSON_FILE.name}")
print(f"- {SIMULATION_CSV_FILE.name}")

print("\n" + "=" * 65)
print("STAGE 3.7 IDS/IPS SIMULATION COMPLETED")
print("=" * 65)

print(
    "\nNote: This is an offline simulation. "
    "No real network traffic was blocked."
)
