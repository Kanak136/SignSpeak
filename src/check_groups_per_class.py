
from pathlib import Path

DATASET_DIR = Path("data/raw/Video_Dataset/Video_Dataset")

for class_dir in sorted(DATASET_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    # Store unique recording prefixes for this class.
    group_names = set()

    for video in class_dir.glob("*.mp4"):
        name = video.stem

        if name.endswith("_left_tilt"):
            name = name[:-10]
        elif name.endswith("_right_tilt"):
            name = name[:-11]

        group_names.add(name)

    print(f"{class_dir.name}: {len(group_names)} recording groups")
