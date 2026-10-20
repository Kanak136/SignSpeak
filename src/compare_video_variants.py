
from pathlib import Path
import cv2
import numpy as np

# Folder containing the sign classes.
DATASET_DIR = Path("data/raw/Video_Dataset/Video_Dataset")

# Start with one class.
LABEL = "Switch"
CLASS_DIR = DATASET_DIR / LABEL

# Find original-looking videos that have both tilt variants.
originals = sorted(
    p for p in CLASS_DIR.glob("*.mp4")
    if not p.stem.endswith(("_left_tilt", "_right_tilt"))
)

selected = None

for original in originals:
    left = original.with_name(original.stem + "_left_tilt.mp4")
    right = original.with_name(original.stem + "_right_tilt.mp4")

    if left.exists() and right.exists():
        selected = (original, left, right)
        break

if selected is None:
    raise FileNotFoundError(
        f"No complete group of three videos found in {CLASS_DIR}"
    )

def read_middle_frame(path):
    # Open a video file.
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open: {path}")

    # Find the approximate middle frame.
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)

    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError(f"Could not read a frame from: {path}")

    # Resize each frame to the same dimensions for comparison.
    frame = cv2.resize(frame, (320, 240))
    return frame

frames = [read_middle_frame(path) for path in selected]

# Display the three middle frames side by side.
titles = ["Original", "Left tilt", "Right tilt"]
panels = []

for title, frame in zip(titles, frames):
    panel = frame.copy()
    cv2.putText(
        panel, title, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 255, 0), 2
    )
    panels.append(panel)

comparison = np.hstack(panels)

print("Comparing these files:")
for path in selected:
    print(path.name)

cv2.imshow("Video variant comparison", comparison)
print("Inspect the three frames. Press any key in the window to close it.")
cv2.waitKey(0)
cv2.destroyAllWindows()
