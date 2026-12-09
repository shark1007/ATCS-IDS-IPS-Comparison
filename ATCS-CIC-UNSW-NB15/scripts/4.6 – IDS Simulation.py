
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime
from collections import Counter


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "random_forest_unsw.joblib"

X_TEST_PATH = PROCESSED_DIR / "X_test.npy"
Y_TEST_PATH = PROCESSED_DIR / "y_test.npy"

LOG_PATH = RESULT_DIR / "unsw_ids_ips_simulation_log.csv"
SUMMARY_PATH = RESULT_DIR / "unsw_ids_ips_simulation_summary.json"

BATCH_SIZE = 25000
THRESHOLD = 0.5


# ============================================================
# 2. LOAD TRAINED MODEL AND TEST DATA
# ============================================================

print("=" * 65)
print("CIC-UNSW-NB15 IDS/IPS SIMULATION")
print("=" * 65)

print("\n[1] Loading trained Random Forest model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

print("\n[2] Loading testing dataset...")

X_test = np.load(X_TEST_PATH, mmap_mode="r")
y_test = np.load(Y_TEST_PATH)

print(f"Testing records: {len(X_test):,}")
print(f"Features: {X_test.shape[1]}")


# ============================================================
# 3. VALIDATE DATA
# ============================================================

print("\n[3] Validating model and testing data...")

if X_test.ndim != 2:
    raise ValueError("X_test must be a 2-dimensional array.")

if len(X_test) != len(y_test):
    raise ValueError("X_test and y_test have different row counts.")

if X_test.shape[1] != model.n_features_in_:
    raise ValueError("Feature count does not match the trained model.")

if not np.isfinite(X_test).all():
    raise ValueError("Testing data contains NaN or infinite values.")

print("Validation successful.")


# ============================================================
# 4. SIMULATE IDS/IPS DETECTION
# ============================================================

print("\n[4] Simulating IDS/IPS detection...")

total_records = len(X_test)

y_pred = np.empty(total_records, dtype=np.int8)
y_score = np.empty(total_records, dtype=np.float32)

start_time = time.time()

for start in range(0, total_records, BATCH_SIZE):

    end = min(start + BATCH_SIZE, total_records)

    batch = X_test[start:end]

    probabilities = model.predict_proba(batch)

    malicious_probability = probabilities[:, 1]

    predictions = (malicious_probability >= THRESHOLD).astype(np.int8)

    y_pred[start:end] = predictions
    y_score[start:end] = malicious_probability

    print(f"Processed {end:,}/{total_records:,} records")


elapsed_time = time.time() - start_time

print(f"\nDetection completed in {elapsed_time:.2f} seconds.")


# ============================================================
# 5. GENERATE IDS/IPS DECISIONS
# ============================================================

print("\n[5] Generating IDS/IPS decisions...")

predicted_labels = []
actions = []
confidence_scores = []

for prediction, probability in zip(y_pred, y_score):

    if prediction == 1:
        predicted_labels.append("Malicious")
        actions.append("SIMULATED_BLOCK")
        confidence_scores.append(float(probability))

    else:
        predicted_labels.append("Benign")
        actions.append("ALLOW")
        confidence_scores.append(float(1 - probability))


# ============================================================
# 6. CREATE SIMULATION LOG
# ============================================================

print("\n[6] Creating simulation logs...")

simulation_log = pd.DataFrame({

    "Record_ID": np.arange(1, total_records + 1),

    "Actual_Label": np.where(
        y_test == 1,
        "Malicious",
        "Benign"
    ),

    "Predicted_Label": predicted_labels,

    "Malicious_Probability": y_score,

    "Confidence": confidence_scores,

    "IDS_IPS_Action": actions

})

simulation_log.to_csv(LOG_PATH, index=False)

print(f"Simulation log saved: {LOG_PATH}")


# ============================================================
# 7. CALCULATE SIMULATION SUMMARY
# ============================================================

print("\n[7] Calculating simulation summary...")

action_counts = Counter(actions)

actual_counts = Counter(
    np.where(y_test == 1, "Malicious", "Benign")
)

predicted_counts = Counter(predicted_labels)

summary = {

    "dataset": "CIC-UNSW-NB15",

    "simulation_type": "Offline IDS/IPS Simulation",

    "simulation_date": datetime.now().isoformat(
        timespec="seconds"
    ),

    "total_records": int(total_records),

    "detection_threshold": THRESHOLD,

    "processing_time_seconds": round(elapsed_time, 2),

    "actual_traffic": {

        "benign": int(actual_counts["Benign"]),

        "malicious": int(actual_counts["Malicious"])

    },

    "predicted_traffic": {

        "benign": int(predicted_counts["Benign"]),

        "malicious": int(predicted_counts["Malicious"])

    },

    "ids_ips_actions": {

        "allow": int(action_counts["ALLOW"]),

        "simulated_block": int(
            action_counts["SIMULATED_BLOCK"]
        )

    }

}


# ============================================================
# 8. SAVE SUMMARY
# ============================================================

with open(SUMMARY_PATH, "w") as file:

    json.dump(summary, file, indent=4)


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("IDS/IPS SIMULATION RESULTS")
print("=" * 65)

print(f"Total records: {total_records:,}")

print("\nActual traffic distribution:")

print(f"Benign:    {actual_counts['Benign']:,}")
print(f"Malicious: {actual_counts['Malicious']:,}")

print("\nPredicted traffic distribution:")

print(f"Benign:    {predicted_counts['Benign']:,}")
print(f"Malicious: {predicted_counts['Malicious']:,}")

print("\nIDS/IPS decisions:")

print(f"ALLOW:            {action_counts['ALLOW']:,}")

print(
    f"SIMULATED BLOCK:  "
    f"{action_counts['SIMULATED_BLOCK']:,}"
)

print("\nProcessing time:")
print(f"{elapsed_time:.2f} seconds")

print("\nSaved files:")

print(LOG_PATH)
print(SUMMARY_PATH)

print("\n" + "=" * 65)
print("IDS/IPS SIMULATION COMPLETED")
print("=" * 65)

print("\nNote: This is an offline simulation.")
print("No actual network traffic was blocked.")
