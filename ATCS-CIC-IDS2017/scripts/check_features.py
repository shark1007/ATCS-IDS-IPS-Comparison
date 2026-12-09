
import pandas as pd

# Change this path to your actual dataset file
df = pd.read_pickle(
    "dataset/processed/cicids2017_cleaned.pkl"
)

print("Dataset shape:", df.shape)
print("\nAll columns:")
for i, col in enumerate(df.columns, start=1):
    print(f"{i}. {col}")

print("\nPossible target columns:")
for col in df.columns:
    if col.lower() in ["label", "class", "target"]:
        print(f"{col}:")
        print(df[col].value_counts(dropna=False))
