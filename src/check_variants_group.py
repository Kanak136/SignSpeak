
from pathlib import Path
from collections import defaultdict

DATASET_DIR = Path("data/raw/Video_Dataset/Video_Dataset")

groups = defaultdict(set)
total_videos = 0

for class_dir in sorted(DATASET_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    for video in class_dir.glob("*.mp4"):
        total_videos += 1
        name = video.stem

        if name.endswith("_left_tilt"):
            base_name = name[:-10]
            variant = "left_tilt"
        elif name.endswith("_right_tilt"):
            base_name = name[:-11]
            variant = "right_tilt"
        else:
            base_name = name
            variant = "original"

        # Include the class name so different classes
        # cannot accidentally be grouped together.
        group_key = (class_dir.name, base_name)
        groups[group_key].add(variant)

complete_groups = sum(
    variants == {"original", "left_tilt", "right_tilt"}
    for variants in groups.values()
)

incomplete_groups = [
    (class_name, base_name, sorted(variants))
    for (class_name, base_name), variants in groups.items()
    if variants != {"original", "left_tilt", "right_tilt"}
]

print("Total videos:", total_videos)
print("Total recording groups:", len(groups))
print("Complete three-video groups:", complete_groups)
print("Incomplete groups:", len(incomplete_groups))

if incomplete_groups:
    print("\nFirst 10 incomplete groups:")
    for group in incomplete_groups[:10]:
        print(group)
