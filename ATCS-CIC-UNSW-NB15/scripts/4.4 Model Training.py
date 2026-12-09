
import numpy as np
import joblib
import json
import time

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

X_TRAIN_PATH = PROCESSED_DIR / "X_train.npy"
Y_TRAIN_PATH = PROCESSED_DIR / "y_train.npy"
FEATURE_PATH = PROCESSED_DIR / "feature_names.pkl"

MODEL_PATH = MODEL_DIR / "random_forest_unsw.joblib"

print("=" * 65)
print("CIC-UNSW-NB15 RANDOM FOREST TRAINING")
print("=" * 65)

# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

print("\n[1] Loading training data...")

X_train = np.load(
    X_TRAIN_PATH,
    mmap_mode="r"
)

y_train = np.load(Y_TRAIN_PATH)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# ==========================================
# 3. LOAD FEATURE NAMES
# ==========================================

print("\n[2] Loading feature names...")

import pickle

with open(FEATURE_PATH, "rb") as file:
    feature_names = pickle.load(file)

print("Number of features:", len(feature_names))

if X_train.shape[1] != len(feature_names):
    raise ValueError("Feature count mismatch.")

if X_train.shape[0] != len(y_train):
    raise ValueError("Training records mismatch.")

# ==========================================
# 4. CHECK TRAINING DATA
# ==========================================

print("\n[3] Validating training data...")

if not np.isfinite(y_train).all():
    raise ValueError("Invalid target values detected.")

if not np.isin(y_train, [0, 1]).all():
    raise ValueError("Unexpected target labels detected.")

print("Target validation successful.")

# ==========================================
# 5. INITIALIZE RANDOM FOREST
# ==========================================

print("\n[4] Initializing Random Forest...")

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=20,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    bootstrap=True,
    max_samples=0.5,
    random_state=42,
    n_jobs=2,
    verbose=1
)

print("Model configuration:")
print(model.get_params())

# ==========================================
# 6. TRAIN MODEL
# ==========================================

print("\n[5] Starting model training...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")

# ==========================================
# 7. SAVE TRAINED MODEL
# ==========================================

print("\n[6] Saving trained model...")

joblib.dump(model, MODEL_PATH, compress=3)

print("Model saved:", MODEL_PATH)

# ==========================================
# 8. SAVE FEATURE NAMES
# ==========================================

joblib.dump(
    feature_names,
    MODEL_DIR / "random_forest_unsw_feature_names.pkl"
)

# ==========================================
# 9. SAVE TRAINING SUMMARY
# ==========================================

summary = {
    "dataset": "CIC-UNSW-NB15",
    "model": "Random Forest",
    "training_records": int(X_train.shape[0]),
    "number_of_features": int(X_train.shape[1]),
    "benign_records": int(np.sum(y_train == 0)),
    "malicious_records": int(np.sum(y_train == 1)),
    "training_time_seconds": round(training_time, 2),
    "parameters": {
        "n_estimators": 50,
        "max_depth": 20,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "bootstrap": True,
        "max_samples": 0.5,
        "random_state": 42,
        "n_jobs": 2
    }
}

summary_path = RESULT_DIR / "unsw_training_summary.json"

with open(summary_path, "w") as file:
    json.dump(summary, file, indent=4)

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("RANDOM FOREST TRAINING COMPLETED")
print("=" * 65)

print("Dataset: CIC-UNSW-NB15")
print("Training records:", X_train.shape[0])
print("Features:", X_train.shape[1])
print(f"Training time: {training_time:.2f} seconds")
print("Model saved successfully.")

print("\nOutput:", MODEL_DIR)
