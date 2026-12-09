
import pandas as pd
from pathlib import Path

# Get the directory containing this Python script
SCRIPT_DIR = Path(__file__).resolve().parent

# Locate CIC-IDS2017 raw dataset
data_folder = SCRIPT_DIR.parent / "dataset" / "raw"

print("Dataset folder:", data_folder)

if not data_folder.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {data_folder}"
    )

csv_files = sorted(data_folder.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {data_folder}")

print("Number of CSV files:", len(csv_files))

for file in csv_files:

    df_temp = pd.read_csv(file, nrows=5)

    df_temp.columns = df_temp.columns.str.strip()

    print("\nFile:", file.name)
    print("Columns:", len(df_temp.columns))
    print(df_temp.head())
