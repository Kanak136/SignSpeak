
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("data/raw/Video_Dataset/Video_Dataset")

total_videos = 0
variant_counts = Counter()
examples = []

for class_dir in sorted(DATASET_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    for video in class_dir.glob("*.mp4"):
        total_videos += 1
        name = video.stem.lower()

        if name.endswith("_left_tilt"):
            variant_counts["left_tilt"] += 1
        elif name.endswith("_right_tilt"):
            variant_counts["right_tilt"] += 1
        else:
            variant_counts["original_or_other"] += 1

        if len(examples) < 12:
            examples.append(video.name)

print("Total videos:", total_videos)
print("\nVideo filename categories:")

for category, count in variant_counts.items():
    print(f"{category}: {count}")

print("\nExample filenames:")
for name in examples:
    print(name)
