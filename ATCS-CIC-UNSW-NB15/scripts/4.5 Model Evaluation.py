
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "random_forest_unsw.joblib"

print("=" * 65)
print("CIC-UNSW-NB15 MODEL EVALUATION")
print("=" * 65)

# ==========================================
# 2. LOAD MODEL AND TEST DATA
# ==========================================

print("\n[1] Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

print("\n[2] Loading testing data...")

X_test = np.load(
    PROCESSED_DIR / "X_test.npy",
    mmap_mode="r"
)

y_test = np.load(
    PROCESSED_DIR / "y_test.npy"
)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# ==========================================
# 3. VALIDATE MODEL AND DATA
# ==========================================

print("\n[3] Validating model and test data...")

if X_test.shape[1] != model.n_features_in_:
    raise ValueError("Feature count mismatch.")

if len(X_test) != len(y_test):
    raise ValueError("Testing record mismatch.")

print("Validation successful.")

# ==========================================
# 4. GENERATE PREDICTIONS IN BATCHES
# ==========================================

print("\n[4] Generating predictions...")

BATCH_SIZE = 25000

y_pred = np.empty(len(y_test), dtype=np.int8)
y_score = np.empty(len(y_test), dtype=np.float32)

for start in range(0, len(y_test), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(y_test))

    batch = X_test[start:end]

    y_pred[start:end] = model.predict(batch)

    y_score[start:end] = model.predict_proba(batch)[:, 1]

    print(f"Processed {end:,}/{len(y_test):,} records")

# ==========================================
# 5. CALCULATE EVALUATION METRICS
# ==========================================

print("\n[5] Calculating evaluation metrics...")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_score)

# ==========================================
# 6. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

specificity = (
    tn / (tn + fp) if (tn + fp) > 0 else 0
)

# ==========================================
# 7. PRINT RESULTS
# ==========================================

print("\n" + "=" * 65)
print("EVALUATION RESULTS")
print("=" * 65)

print(f"Accuracy:     {accuracy:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Recall:       {recall:.4f}")
print(f"F1-score:     {f1:.4f}")
print(f"ROC-AUC:      {roc_auc:.4f}")
print(f"FPR:          {fpr:.4f}")
print(f"FNR:          {fnr:.4f}")
print(f"Specificity:  {specificity:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malicious"],
        zero_division=0
    )
)

# ==========================================
# 8. SAVE CONFUSION MATRIX
# ==========================================

print("\n[6] Saving confusion matrix...")

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malicious"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("CIC-UNSW-NB15 Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "unsw_confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# 9. SAVE ROC CURVE
# ==========================================

print("\n[7] Saving ROC curve...")

RocCurveDisplay.from_predictions(
    y_test,
    y_score
)

plt.title("CIC-UNSW-NB15 ROC Curve")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "unsw_roc_curve.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. SAVE PREDICTIONS
# ==========================================

np.save(
    RESULT_DIR / "unsw_y_pred.npy",
    y_pred
)

np.save(
    RESULT_DIR / "unsw_y_score.npy",
    y_score
)

# ==========================================
# 11. SAVE EVALUATION SUMMARY
# ==========================================

summary = {
    "dataset": "CIC-UNSW-NB15",
    "model": "Random Forest",
    "testing_records": int(len(y_test)),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "false_positive_rate": float(fpr),
    "false_negative_rate": float(fnr),
    "specificity": float(specificity),
    "confusion_matrix": {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }
}

with open(
    RESULT_DIR / "unsw_evaluation.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("MODEL EVALUATION COMPLETED")
print("=" * 65)

print("Evaluation records:", len(y_test))
print("Results saved to:", RESULT_DIR)
