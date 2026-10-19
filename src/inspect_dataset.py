from pathlib import Path
import pandas as pd 
import cv2

DATASET_DIR = Path("data/raw/Video_Dataset/Video_Dataset")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR.resolve()}"
    )
print("Dataset folder found!")
print("Dataset location:", DATASET_DIR.resolve())

# Supported video file formats
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

# Find all class folders, such as Bear, Break, and Busy.
class_folders = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

print("Number of sign classes:", len(class_folders))

# Store information about every video.
records = []

# Examine each class folder.
for class_folder in class_folders:

    # Find videos inside this class folder and its subfolders.
    videos = sorted(
        file for file in class_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VIDEO_EXTENSIONS
    )

    print(f"{class_folder.name}: {len(videos)} videos")

    # Inspect each video.
    for video_path in videos:
        cap = cv2.VideoCapture(str(video_path))

        opened = cap.isOpened()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        duration = (
            frame_count / fps
            if fps > 0
            else None
        )

        success, frame = cap.read()
        readable = opened and success and frame is not None

        cap.release()

        records.append({
            "label": class_folder.name,
            "video_path": str(video_path),
            "readable": readable,
            "frame_count": frame_count,
            "fps": fps,
            "duration_seconds": duration
        })

# Convert our collected information into a table.
df = pd.DataFrame(records)

# Save the table as a CSV file.
csv_path = OUTPUT_DIR / "dataset_inventory.csv"
df.to_csv(csv_path, index=False)

print("\nTotal videos:", len(df))

if not df.empty:
    print("Readable videos:", int(df["readable"].sum()))
    print("Unreadable videos:", int((~df["readable"]).sum()))

    print("\nVideos per class:")
    print(df.groupby("label").size().sort_values())

print("\nInventory saved to:", csv_path.resolve())

# Debug: inspect the folder structure.
print("\n--- Folder structure check ---")

for item in DATASET_DIR.iterdir():
    print("ROOT:", item.name, "| Is folder:", item.is_dir())

    if item.is_dir():
        for child in list(item.iterdir())[:10]:
            print("    CHILD:", child.name, "| Is folder:", child.is_dir())
