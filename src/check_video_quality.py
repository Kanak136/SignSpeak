
from pathlib import Path
import pandas as pd

# Locate the inventory created by our previous script.
INVENTORY_PATH = Path("outputs/dataset_inventory.csv")

# Stop if the inventory does not exist.
if not INVENTORY_PATH.exists():
    raise FileNotFoundError(
        f"Inventory file not found: {INVENTORY_PATH.resolve()}"
    )

# Load the inventory into a DataFrame.
df = pd.read_csv(INVENTORY_PATH)

# Display basic statistics for video duration and frame count.
print("\n--- Video Quality Summary ---")
print("Total videos:", len(df))
print("Total classes:", df["label"].nunique())

print("\nFrame count statistics:")
print(df["frame_count"].describe())

print("\nDuration statistics (seconds):")
print(df["duration_seconds"].describe())

# Count videos with unusually short durations.
short_videos = df[df["duration_seconds"] < 1]

print("\nVideos shorter than 1 second:", len(short_videos))

# Show the five shortest videos.
print("\nFive shortest videos:")
print(
    df.sort_values("duration_seconds")[
        ["label", "video_path", "frame_count", "fps", "duration_seconds"]
    ].head(5).to_string(index=False)
)
