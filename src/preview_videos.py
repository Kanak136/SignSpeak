
from pathlib import Path
import cv2

DATASET_DIR = Path("data/raw/Video_Dataset/Video_Dataset")
LABEL = "Switch"

video_files = sorted((DATASET_DIR / LABEL).glob("*.mp4"))

if not video_files:
    raise FileNotFoundError(f"No videos found for {LABEL}")

video_path = video_files[0]
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(f"Could not open {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
delay = max(1, int(1000 / fps)) if fps > 0 else 33

print("Playing:", video_path.name)
print("Press Q to close the video.")

while True:
    success, frame = cap.read()

    if not success:
        break

    cv2.imshow(f"Sign preview: {LABEL}", frame)

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
