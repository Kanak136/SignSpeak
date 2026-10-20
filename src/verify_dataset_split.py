
from pathlib import Path
import pandas as pd

SPLIT_PATH = Path("outputs/dataset_split.csv")
df = pd.read_csv(SPLIT_PATH)

# Each label + group combination should have only one split.
split_counts = df.groupby(["label", "group"])["split"].nunique()

leaked_groups = split_counts[split_counts > 1]

print("Total videos:", len(df))
print("Unique classes:", df["label"].nunique())
print("Unique recording groups:", df[["label", "group"]].drop_duplicates().shape[0])
print("Groups appearing in multiple splits:", len(leaked_groups))

if len(leaked_groups) == 0:
    print("PASS: No recording group crosses dataset splits.")
else:
    print("WARNING: Some recording groups appear in multiple splits.")
    print(leaked_groups)
