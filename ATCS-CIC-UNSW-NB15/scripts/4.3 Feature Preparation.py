
import pandas as pd
import numpy as np
import pickle

from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

INPUT_PATH = PROCESSED_DIR / "unsw_binary.pkl"

print("=" * 65)
print("CIC-UNSW-NB15 FEATURE PREPARATION")
print("=" * 65)

# ==========================================
# 2. LOAD PROCESSED DATASET
# ==========================================

print("\n[1] Loading processed dataset...")

df = pd.read_pickle(INPUT_PATH)

print("Dataset shape:", df.shape)

# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

print("\n[2] Separating features and target...")

if "Target" not in df.columns:
    raise ValueError("Target column not found.")

if "AttackLabel" not in df.columns:
    raise ValueError("AttackLabel column not found.")

# Remove original attack label to prevent
# target leakage.

X_df = df.drop(
    columns=["Target", "AttackLabel"]
)

y = df["Target"].to_numpy(dtype=np.int8)

feature_names = X_df.columns.tolist()

print("Number of features:", len(feature_names))
print("Target shape:", y.shape)

# ==========================================
# 4. CHECK FEATURE DATA TYPES
# ==========================================

print("\n[3] Checking feature data types...")

non_numeric = X_df.select_dtypes(
    exclude=np.number
).columns.tolist()

if non_numeric:
    raise ValueError(
        f"Non-numeric features detected: {non_numeric}"
    )

print("All features are numerical.")

# ==========================================
# 5. CONVERT FEATURES TO FLOAT32
# ==========================================

print("\n[4] Converting features to float32...")

X = X_df.to_numpy(
    dtype=np.float32,
    copy=True
)

del X_df

print("Feature matrix shape:", X.shape)
print("Feature data type:", X.dtype)

# ==========================================
# 6. CHECK INVALID VALUES
# ==========================================

print("\n[5] Checking invalid values...")

if np.isnan(X).any():
    raise ValueError(
        "Missing values detected. Imputation is required."
    )

if np.isinf(X).any():
    raise ValueError(
        "Infinite values detected. Cleaning is required."
    )

print("No missing or infinite values.")

# ==========================================
# 7. CHECK TARGET DISTRIBUTION
# ==========================================

print("\n[6] Checking target distribution...")

unique, counts = np.unique(
    y,
    return_counts=True
)

for label, count in zip(unique, counts):

    class_name = (
        "Benign" if label == 0 else "Malicious"
    )

    print(f"{class_name}: {count:,}")

# ==========================================
# 8. TRAIN-TEST SPLIT
# ==========================================

print("\n[7] Splitting dataset...")

indices = np.arange(len(y))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

print("\nTraining data:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting data:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# ==========================================
# 9. VERIFY CLASS DISTRIBUTION
# ==========================================

print("\n[8] Training class distribution:")

print(
    pd.Series(y_train).value_counts().sort_index()
)

print("\nTesting class distribution:")

print(
    pd.Series(y_test).value_counts().sort_index()
)

# ==========================================
# 10. SAVE PREPARED DATA
# ==========================================

print("\n[9] Saving prepared datasets...")

np.save(
    PROCESSED_DIR / "X_train.npy",
    X_train
)

np.save(
    PROCESSED_DIR / "X_test.npy",
    X_test
)

np.save(
    PROCESSED_DIR / "y_train.npy",
    y_train
)

np.save(
    PROCESSED_DIR / "y_test.npy",
    y_test
)

with open(
    PROCESSED_DIR / "feature_names.pkl",
    "wb"
) as file:

    pickle.dump(feature_names, file)

print("All files saved successfully.")

# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("FEATURE PREPARATION COMPLETED")
print("=" * 65)

print("Total records:", len(y))
print("Total features:", len(feature_names))

print("Training records:", len(y_train))
print("Testing records:", len(y_test))

print("Training percentage: 80%")
print("Testing percentage: 20%")

print("Random state: 42")
print("Stratified splitting: Enabled")

print("\nOutput directory:", PROCESSED_DIR)
