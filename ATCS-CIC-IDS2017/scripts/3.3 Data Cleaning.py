from pathlib import Path
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. Locate the project folders and load the combined dataset
# ------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT / "dataset" / "processed"
INPUT_FILE = PROCESSED / "cicids2017_combined.pkl"
OUTPUT_FILE = PROCESSED / "cicids2017_cleaned.pkl"

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find {INPUT_FILE}. Run '3.2 Combine.py' first "
        "and make sure it saves cicids2017_combined.pkl in dataset/processed."
    )

# Load the dataset saved by 3.2 Combine.py.
# This script does not need the 'dataframes' variable from 3.2.
df_clean = pd.read_pickle(INPUT_FILE)

print("Loaded combined dataset:", df_clean.shape)

# ------------------------------------------------------------
# 2. Check and clean the label column
# ------------------------------------------------------------
df_clean.columns = df_clean.columns.astype(str).str.strip()

if "Label" not in df_clean.columns:
    raise ValueError("The combined dataset does not contain a 'Label' column.")

df_clean["Label"] = df_clean["Label"].astype("string").str.strip()
df_clean["Label"] = df_clean["Label"].replace("", pd.NA)

rows_before_label_check = len(df_clean)
df_clean = df_clean.dropna(subset=["Label"]).copy()
rows_removed_missing_label = rows_before_label_check - len(df_clean)

print("Rows removed because Label was missing:", rows_removed_missing_label)
print("Original attack labels:")
print(df_clean["Label"].value_counts())

# ------------------------------------------------------------
# 3. Convert network-flow features to numeric values
# ------------------------------------------------------------
# These columns are identifiers or labels, not numeric model features.
identifier_columns = {
    "Label",
    "_source_file",
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
}

for column in df_clean.columns:
    if column not in identifier_columns:
        df_clean[column] = pd.to_numeric(df_clean[column], errors="coerce")

# ------------------------------------------------------------
# 4. Replace positive and negative infinity with missing values
# ------------------------------------------------------------
numeric_columns = df_clean.select_dtypes(include=[np.number]).columns

df_clean[numeric_columns] = df_clean[numeric_columns].replace(
    [np.inf, -np.inf], np.nan
)

infinite_values_remaining = np.isinf(df_clean[numeric_columns]).sum().sum()

print("Infinite values remaining:", int(infinite_values_remaining))

# Do not impute missing values in this script.
# Median imputation should be fitted on training data only, after splitting.
missing_by_column = df_clean.isna().sum()
missing_by_column = missing_by_column[missing_by_column > 0].sort_values(ascending=False)
print("Total missing values after infinity handling:", int(df_clean.isna().sum().sum()))
if not missing_by_column.empty:
    print("Columns containing missing values:")
    print(missing_by_column.head(20))
else:
    print("No missing values found.")

# ------------------------------------------------------------
# 5. Find and remove exact duplicate records
# ------------------------------------------------------------
# Ignore _source_file so the same flow appearing in different CSV files
# can be recognised as a duplicate. Keep Label in the comparison so that
# records with conflicting labels are not treated as identical.
duplicate_columns = [
    column for column in df_clean.columns
    if column != "_source_file"
]

# Count rows before removing duplicates
rows_before_deduplication = len(df_clean)

# Identify duplicate records
duplicate_mask = df_clean.duplicated(
    subset=duplicate_columns,
    keep="first"
)

# Count duplicate records
duplicate_count = int(duplicate_mask.sum())

print("\nExact duplicate rows found:", duplicate_count)

# Show duplicate records by attack category
if duplicate_count > 0:
    print("\nDuplicate records by original label:")
    print(
        df_clean.loc[duplicate_mask, "Label"].value_counts()
    )

# Remove duplicate records
df_clean = df_clean.loc[~duplicate_mask].copy()

# Display results
print("\nRows before duplicate removal:", rows_before_deduplication)
print("Rows after duplicate removal:", len(df_clean))
print(
    "Duplicate rows removed:",
    rows_before_deduplication - len(df_clean)
)

# ------------------------------------------------------------
# 6. Convert original labels into binary labels
# ------------------------------------------------------------

df_clean["BinaryLabel"] = (
    df_clean["Label"]
    .str.upper()
    .eq("BENIGN")
    .map({True: 0, False: 1})
    .astype("int8")
)

print("\nBinary classification distribution:")

binary_counts = (
    df_clean["BinaryLabel"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

binary_counts.index = [
    "BENIGN (0)",
    "MALICIOUS (1)"
]

print(binary_counts)


# ------------------------------------------------------------
# 7. Save the cleaned dataset
# ------------------------------------------------------------

PROCESSED.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = PROCESSED / "cicids2017_cleaned.pkl"

df_clean.to_pickle(OUTPUT_FILE)

print("\nFinal cleaned dataset shape:", df_clean.shape)

print(
    "Total missing values retained for later imputation:",
    int(df_clean.isna().sum().sum())
)

print("\nCleaned dataset saved to:")
print(OUTPUT_FILE)

print("\nData cleaning completed successfully!")
