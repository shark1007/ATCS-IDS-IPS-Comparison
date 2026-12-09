import pandas as pd
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

data_folder = PROJECT_DIR / "dataset" / "raw"

csv_files = sorted(data_folder.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {data_folder}")

dataframes = []
expected_columns = None

for file in csv_files:

    temp = pd.read_csv(file, low_memory=False)

    # Remove unnecessary whitespace from column names
    temp.columns = temp.columns.str.strip()
    if temp.empty or temp.columns.has_duplicates or "Label" not in temp.columns:
        raise ValueError(f"{file.name} must contain rows, unique columns, and a Label column.")
    if "_source_file" in temp.columns:
        raise ValueError(f"{file.name} contains the reserved column '_source_file'.")
    if expected_columns is None:
        expected_columns = set(temp.columns)
    elif set(temp.columns) != expected_columns:
        raise ValueError(f"{file.name} has different columns from {csv_files[0].name}.")

    # Keep track of the original source file
    temp["_source_file"] = file.name

    dataframes.append(temp)

# Combine all CSV files
df = pd.concat(dataframes, ignore_index=True)

print("Combined dataset shape:", df.shape)

# Remove whitespace around labels
df["Label"] = df["Label"].astype("string").str.strip()

# Count each traffic category
print(df["Label"].value_counts())

# Count benign and malicious traffic
print("\nNumber of records:", len(df))

# Check missing values
print("Missing values:")
print(df.isnull().sum().sort_values(ascending=False).head(20))

# Check infinite values in numerical columns
numeric_df = df.select_dtypes(include=np.number)

print("\nInfinite values:")
print(np.isinf(numeric_df).sum().sort_values(ascending=False).head(20))


processed_folder = PROJECT_DIR / "dataset" / "processed"
processed_folder.mkdir(parents=True, exist_ok=True)

combined_file = processed_folder / "cicids2017_combined.pkl"
df.to_pickle(combined_file)

print("Combined dataset saved to:", combined_file)
