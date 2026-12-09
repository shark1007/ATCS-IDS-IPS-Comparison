import gc
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def feature_fingerprints(features):
    """Fingerprint model feature rows in batches, including standardized zeros and NaNs."""
    fingerprints = np.empty(len(features), dtype=np.uint64)
    for start in range(0, len(features), 25_000):
        batch = features.iloc[start:start + 25_000].to_numpy(copy=True)
        batch[batch == 0] = 0.0
        batch[np.isnan(batch)] = np.nan
        fingerprints[start:start + len(batch)] = pd.util.hash_pandas_object(
            pd.DataFrame(batch, copy=False), index=False
        ).to_numpy()
    return fingerprints


PROJECT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT / "dataset" / "processed"
INPUT_FILE = PROCESSED / "cicids2017_cleaned.pkl"

if not INPUT_FILE.is_file():
    raise FileNotFoundError(f"Missing {INPUT_FILE}. Run Stage 3.3 first.")

df = pd.read_pickle(INPUT_FILE)
print("Cleaned dataset:", df.shape)

labels = df.pop("BinaryLabel")
if labels.isna().any() or not np.array_equal(np.unique(labels), [0, 1]):
    raise ValueError("The cleaned dataset must contain both binary label classes, 0 and 1.")
y = labels.astype(np.int8)
del labels

identifier_columns = ["Label", "_source_file", "Flow ID", "Source IP", "Destination IP", "Timestamp"]
df.drop(columns=identifier_columns, errors="ignore", inplace=True)
X = df.select_dtypes(include=[np.number]).astype(np.float32)
del df
X.replace([np.inf, -np.inf], np.nan, inplace=True)

if X.empty or X.columns.has_duplicates:
    raise ValueError("Expected a non-empty set of uniquely named numeric features.")

columns_to_drop = []
header_length = "Fwd Header Length"
duplicate_header_length = "Fwd Header Length.1"
if {header_length, duplicate_header_length}.issubset(X.columns) and X[header_length].equals(X[duplicate_header_length]):
    X.drop(columns=duplicate_header_length, inplace=True)
    columns_to_drop.append(duplicate_header_length)
    print("Redundant feature removed:", duplicate_header_length)

# Deduplicate on the model features alone, after converting to the model dtype.
# Discard all copies of a feature row if its binary labels conflict.
fingerprints = feature_fingerprints(X)
conflicting_fingerprints = np.intersect1d(fingerprints[y == 0], fingerprints[y == 1])
conflict_mask = np.isin(fingerprints, conflicting_fingerprints)
duplicate_mask = pd.Series(fingerprints).duplicated().to_numpy()
keep = ~(conflict_mask | duplicate_mask)
conflicting_rows = int(conflict_mask.sum())
duplicate_rows = int((duplicate_mask & ~conflict_mask).sum())

X, y = X.iloc[keep], y.iloc[keep]
del fingerprints, conflicting_fingerprints, conflict_mask, duplicate_mask, keep
gc.collect()

print("Rows removed for conflicting binary labels:", conflicting_rows)
print("Additional duplicate feature rows removed:", duplicate_rows)
print("Rows available for splitting:", len(X))
if y.value_counts().reindex([0, 1], fill_value=0).min() < 2:
    raise ValueError("Each binary class needs at least two rows after feature deduplication.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
del X, y
gc.collect()

# Fit missing-value replacements on the training rows, then apply them to both splits.
imputation_values = {}
empty_training_columns = []
for column in X_train.columns:
    if not (X_train[column].isna().any() or X_test[column].isna().any()):
        continue
    median_value = X_train[column].median()
    if pd.isna(median_value):
        empty_training_columns.append(column)
        continue
    imputation_values[column] = float(median_value)
    X_train[column] = X_train[column].fillna(np.float32(median_value))
    X_test[column] = X_test[column].fillna(np.float32(median_value))

if empty_training_columns:
    X_train.drop(columns=empty_training_columns, inplace=True)
    X_test.drop(columns=empty_training_columns, inplace=True)
    columns_to_drop.extend(empty_training_columns)

if X_train.shape[1] == 0 or X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Preprocessing did not produce a complete numeric feature set.")

# Imputation or dropping a column can make previously different rows identical.
# Exclude these overlaps from the held-out split before evaluation.
train_fingerprints = feature_fingerprints(X_train)
test_fingerprints = feature_fingerprints(X_test)
test_overlap = np.isin(test_fingerprints, train_fingerprints)
overlapping_test_rows = int(test_overlap.sum())
if overlapping_test_rows:
    X_test, y_test = X_test.iloc[~test_overlap], y_test.iloc[~test_overlap]
if y_train.nunique() != 2 or y_test.nunique() != 2:
    raise ValueError("Both binary classes must remain in each split after preprocessing.")
print("Test rows removed for post-imputation overlap:", overlapping_test_rows)

feature_names = X_train.columns.tolist()
np.save(PROCESSED / "X_train.npy", X_train.to_numpy(dtype=np.float32, copy=False))
np.save(PROCESSED / "y_train.npy", y_train.to_numpy(dtype=np.int8))
del X_train
gc.collect()
np.save(PROCESSED / "X_test.npy", X_test.to_numpy(dtype=np.float32, copy=False))
np.save(PROCESSED / "y_test.npy", y_test.to_numpy(dtype=np.int8))

joblib.dump(feature_names, PROCESSED / "feature_names.pkl")
joblib.dump(imputation_values, PROCESSED / "median_imputation_values.pkl")
joblib.dump(columns_to_drop, PROCESSED / "dropped_features.pkl")

# Write the manifest last to tie the model and evaluation to the same prepared arrays.
array_sha256 = {}
for name in ("X_train.npy", "y_train.npy", "X_test.npy", "y_test.npy"):
    with (PROCESSED / name).open("rb") as array_file:
        array_sha256[name] = hashlib.file_digest(array_file, "sha256").hexdigest()
manifest = {"feature_names": feature_names, "array_sha256": array_sha256}
manifest["dataset_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
manifest["rows_removed"] = {
    "conflicting_labels": conflicting_rows,
    "duplicate_features": duplicate_rows,
    "test_overlap_after_imputation": overlapping_test_rows,
}
(PROCESSED / "prepared_dataset.json").write_text(
    json.dumps(manifest, indent=4) + "\n", encoding="utf-8"
)

print("Training records:", len(y_train), "| classes:", y_train.value_counts().sort_index().to_dict())
print("Testing records:", len(y_test), "| classes:", y_test.value_counts().sort_index().to_dict())
print("Number of features:", len(feature_names))
print("Feature preparation completed. Outputs:", PROCESSED)
