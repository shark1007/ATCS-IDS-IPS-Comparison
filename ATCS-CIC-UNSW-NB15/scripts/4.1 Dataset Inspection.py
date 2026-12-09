
import pandas as pd
from pathlib import Path
from collections import Counter

# ==========================================
# 1. SET DATASET PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "dataset" / "raw"

FILES = [
    "Data.csv",
    "Label.csv",
    "CICFlowMeter_out.csv",
    "Readme.txt"
]

print("=" * 65)
print("CIC-UNSW-NB15 DATASET INSPECTION")
print("=" * 65)

# ==========================================
# 2. CHECK FILE EXISTENCE
# ==========================================

print("\n[1] FILE EXISTENCE CHECK")

for filename in FILES:
    file_path = RAW_DIR / filename

    if file_path.exists():
        size_mb = file_path.stat().st_size / (1024 * 1024)

        print(f"[FOUND] {filename}")
        print(f"        Size: {size_mb:.2f} MB")
    else:
        print(f"[MISSING] {filename}")

# ==========================================
# 3. INSPECT README
# ==========================================

print("\n[2] README CONTENT")

readme_path = RAW_DIR / "Readme.txt"

if readme_path.exists():
    with open(readme_path, "r", encoding="utf-8",
              errors="replace") as file:
        print(file.read())
else:
    print("Readme.txt not found.")

# ==========================================
# 4. INSPECT CSV FILES
# ==========================================

def inspect_csv(filename):

    file_path = RAW_DIR / filename

    if not file_path.exists():
        print(f"\nCannot inspect {filename}: file not found.")
        return

    print("\n" + "=" * 65)
    print(f"INSPECTING: {filename}")
    print("=" * 65)

    # Display the first five raw lines
    print("\nFirst five raw lines:")

    with open(file_path, "r", encoding="utf-8-sig",
              errors="replace") as file:

        for i in range(5):
            line = file.readline()

            if not line:
                break

            print(line[:500].rstrip())

    # Read a small preview
    try:
        preview = pd.read_csv(
            file_path,
            nrows=5,
            low_memory=False
        )

        print("\nDetected columns:")
        print(preview.columns.tolist())

        print("\nFirst five rows:")
        print(preview.to_string(index=False))

        print("\nDetected data types:")
        print(preview.dtypes)

    except Exception as error:
        print(f"Preview error: {error}")
        return

    # ======================================
    # 5. COUNT ROWS AND MISSING VALUES
    # ======================================

    print("\nProcessing CSV in chunks...")

    total_rows = 0
    missing_counts = None
    label_counts = Counter()

    try:
        for chunk in pd.read_csv(
            file_path,
            chunksize=100_000,
            low_memory=False
        ):

            total_rows += len(chunk)

            # Count missing values
            chunk_missing = chunk.isna().sum()

            if missing_counts is None:
                missing_counts = chunk_missing
            else:
                missing_counts += chunk_missing

            # Count values in Label.csv
            if filename == "Label.csv":

                for column in chunk.columns:
                    counts = chunk[column].value_counts(
                        dropna=False
                    )

                    for value, count in counts.items():
                        label_counts[(column, str(value))] += count

        print(f"\nTotal rows: {total_rows:,}")
        print(f"Total columns: {len(preview.columns)}")

        print("\nMissing values:")

        if missing_counts is not None:
            missing_counts = missing_counts[
                missing_counts > 0
            ]

            if len(missing_counts) > 0:
                print(missing_counts)
            else:
                print("No missing values found.")

        if filename == "Label.csv":

            print("\nLabel value distribution:")

            for (column, value), count in label_counts.most_common():
                print(f"{column}: {value} = {count:,}")

    except Exception as error:
        print(f"Full inspection error: {error}")


# ==========================================
# 6. INSPECT DATA AND LABEL FILES
# ==========================================

inspect_csv("Data.csv")
inspect_csv("Label.csv")

# ==========================================
# 7. INSPECT ORIGINAL FLOW FILE
# ==========================================

inspect_csv("CICFlowMeter_out.csv")

# ==========================================
# 8. FINISH
# ==========================================

print("\n" + "=" * 65)
print("DATASET INSPECTION COMPLETED")
print("=" * 65)
