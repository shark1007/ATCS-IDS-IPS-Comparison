
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "dataset" / "raw"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = RAW_DIR / "Data.csv"
LABEL_PATH = RAW_DIR / "Label.csv"

OUTPUT_PATH = PROCESSED_DIR / "unsw_binary.pkl"

print("=" * 60)
print("CIC-UNSW-NB15 DATA INTEGRATION AND CLEANING")
print("=" * 60)

# ==========================================
# 2. LOAD DATA AND LABELS
# ==========================================

print("\n[1] Loading dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)
labels = pd.read_csv(LABEL_PATH, low_memory=False)

print("Data shape:", df.shape)
print("Label shape:", labels.shape)

# ==========================================
# 3. VERIFY ROW ALIGNMENT
# ==========================================

print("\n[2] Verifying dataset alignment...")

if len(df) != len(labels):
    raise ValueError(
        "Data.csv and Label.csv have different row counts!"
    )

if "Label" not in labels.columns:
    raise ValueError("Label column not found.")

print("Row counts match:", len(df))

# ==========================================
# 4. VALIDATE NUMERICAL LABELS
# ==========================================

print("\n[3] Validating labels...")

labels["Label"] = pd.to_numeric(
    labels["Label"],
    errors="raise"
)

if labels["Label"].isna().any():
    raise ValueError("Missing labels detected.")

valid_labels = set(labels["Label"].unique())

expected_labels = set(range(10))

if not valid_labels.issubset(expected_labels):
    raise ValueError(
        f"Unexpected label values: {valid_labels}"
    )

print("Detected labels:", sorted(valid_labels))

# ==========================================
# 5. ATTACH ORIGINAL LABELS
# ==========================================

print("\n[4] Attaching labels...")

df["AttackLabel"] = labels["Label"].astype("int8").values

# ==========================================
# 6. CREATE BINARY TARGET
# ==========================================

print("\n[5] Creating binary classification target...")

# 0 = Benign
# 1 = Malicious

df["Target"] = (
    df["AttackLabel"] != 0
).astype("int8")

print("\nBinary class distribution:")

print(
    df["Target"].value_counts().sort_index()
)

print("\nClass percentages:")

print(
    (df["Target"].value_counts(normalize=True)
     .sort_index() * 100).round(2)
)

# ==========================================
# 7. CHECK INFINITE VALUES
# ==========================================

print("\n[6] Checking infinite values...")

feature_columns = [
    col for col in df.columns
    if col not in ["AttackLabel", "Target"]
]

numeric_columns = df[feature_columns].select_dtypes(
    include=np.number
).columns

infinity_counts = {}

for column in numeric_columns:

    values = df[column].to_numpy(
        dtype=np.float64,
        copy=False
    )

    count = int(np.isinf(values).sum())

    if count > 0:
        infinity_counts[column] = count

if infinity_counts:

    print("Infinite values detected:")

    for column, count in infinity_counts.items():
        print(f"{column}: {count}")

    # Replace infinity with NaN.
    # Imputation will be handled during feature preparation.
    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

else:
    print("No infinite values detected.")

# ==========================================
# 8. CHECK MISSING VALUES
# ==========================================

print("\n[7] Checking missing values...")

missing = df[feature_columns].isna().sum()

missing = missing[missing > 0]

if len(missing) > 0:
    print(missing)
else:
    print("No missing values detected.")

# ==========================================
# 9. SAVE PROCESSED DATASET
# ==========================================

print("\n[8] Saving processed dataset...")

df.to_pickle(OUTPUT_PATH)

print("Saved:", OUTPUT_PATH)
print("Final dataset shape:", df.shape)

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DATA INTEGRATION COMPLETED")
print("=" * 60)

print("Total records:", len(df))
print("Total features:", len(feature_columns))
print("Benign records:", int((df["Target"] == 0).sum()))
print("Malicious records:", int((df["Target"] == 1).sum()))

print("\nOriginal files remain unchanged.")
print("Processed dataset saved successfully.")
