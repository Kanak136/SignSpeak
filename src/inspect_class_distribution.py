
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path("outputs/landmarks_full")

for split in ["train", "validation", "test"]:

    print(f"\n========== {split.upper()} CLASS DISTRIBUTION ==========")

    class_counts = Counter()

    for file_path in (ROOT / split).rglob("*.npz"):

        with np.load(file_path, allow_pickle=False) as data:
            label = str(data["label"].item())

        class_counts[label] += 1

    for label, count in sorted(class_counts.items()):
        print(f"{label}: {count}")

    print("Total classes:", len(class_counts))
    print("Total videos:", sum(class_counts.values()))
    print("Minimum videos per class:", min(class_counts.values()))
    print("Maximum videos per class:", max(class_counts.values()))
