
from pathlib import Path
import numpy as np

# Main folder containing extracted landmark files
ROOT = Path("outputs/landmarks_full")

# Dataset splits
SPLITS = ["train", "validation", "test"]

all_lengths = []

print("========== SEQUENCE LENGTH ANALYSIS ==========\n")

for split in SPLITS:

    # Find all extracted files in this split
    files = list((ROOT / split).rglob("*.npz"))

    split_lengths = []
    class_counts = {}

    for file_path in files:

        # Open the saved landmark file
        with np.load(file_path, allow_pickle=False) as data:

            landmarks = data["landmarks"]
            label = str(data["label"].item())

            # Number of frames in this video
            frame_count = landmarks.shape[0]

            split_lengths.append(frame_count)
            all_lengths.append(frame_count)

            # Count videos belonging to each sign class
            class_counts[label] = class_counts.get(label, 0) + 1

    print(f"--- {split.upper()} ---")
    print("Total videos:", len(files))
    print("Number of classes:", len(class_counts))

    print(
        "Videos per class:",
        f"Minimum = {min(class_counts.values())},",
        f"Maximum = {max(class_counts.values())}"
    )

    print(
        "Frame count:",
        f"Minimum = {min(split_lengths)},",
        f"Maximum = {max(split_lengths)},",
        f"Average = {np.mean(split_lengths):.2f}"
    )

    print()

# Analyse all videos together
lengths = np.array(all_lengths)

print("========== COMPLETE DATASET ==========")
print("Total videos:", len(lengths))
print("Minimum frames:", lengths.min())
print("Maximum frames:", lengths.max())
print("Average frames:", round(lengths.mean(), 2))
print("Median frames:", np.median(lengths))

print("\nFrame-count percentiles:")

for percentile in [25, 50, 75, 90, 95, 99]:
    value = np.percentile(lengths, percentile)
    print(f"{percentile}th percentile: {value:.2f}")
