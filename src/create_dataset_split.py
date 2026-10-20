
from pathlib import Path
import random
import pandas as pd

DATASET_DIR = Path("data/raw/Video_Dataset/Video_Dataset")
OUTPUT_PATH = Path("outputs/dataset_split.csv")

# Makes the split reproducible when we run the script again.
random.seed(42)

records = []

for class_dir in sorted(DATASET_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    # Map each recording group to its video variants.
    groups = {}

    for video in class_dir.glob("*.mp4"):
        name = video.stem

        if name.endswith("_left_tilt"):
            base_name = name[:-10]
        elif name.endswith("_right_tilt"):
            base_name = name[:-11]
        else:
            base_name = name

        groups.setdefault(base_name, []).append(video)

    group_names = sorted(groups)
    random.shuffle(group_names)

    total_groups = len(group_names)

    # Reserve approximately 15% for validation and test.
    test_count = max(1, round(total_groups * 0.15))
    validation_count = max(1, round(total_groups * 0.15))

    # Ensure at least one group remains for training.
    while test_count + validation_count >= total_groups:
        validation_count -= 1

    test_groups = set(group_names[:test_count])
    validation_groups = set(
        group_names[test_count:test_count + validation_count]
    )

    for group_name, videos in groups.items():
        if group_name in test_groups:
            split = "test"
        elif group_name in validation_groups:
            split = "validation"
        else:
            split = "train"

        for video in videos:
            records.append({
                "label": class_dir.name,
                "group": group_name,
                "video_path": str(video),
                "split": split,
            })

df = pd.DataFrame(records)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("Total videos:", len(df))
print("\nVideos per split:")
print(df["split"].value_counts())

print("\nGroups per split:")
print(
    df[["label", "group", "split"]]
    .drop_duplicates()["split"]
    .value_counts()
)

print("\nVideos per class and split:")
print(pd.crosstab(df["label"], df["split"]))

print("\nSaved split manifest to:", OUTPUT_PATH.resolve())
