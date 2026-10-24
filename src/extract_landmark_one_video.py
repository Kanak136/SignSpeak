
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# 1. Define input and output paths
VIDEO_DIR = Path(
    "data/raw/Video_Dataset/Video_Dataset/Switch"
)
MODEL_PATH = Path("models/hand_landmarker.task")
OUTPUT_DIR = Path("outputs/landmarks")

# 2. Check that the model exists
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

# 3. Select one video
video_files = sorted(VIDEO_DIR.glob("*.mp4"))

if not video_files:
    raise FileNotFoundError(
        f"No videos found in {VIDEO_DIR}"
    )

video_path = video_files[0]
print("Processing:", video_path.name)

# 4. Open the video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("Total video frames:", total_frames)

# 5. Create the output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / f"{video_path.stem}.npy"

# 6. Configure MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH.resolve())
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5
)

# 7. Process every frame
all_frames = []
frames_with_hands = 0
frame_number = 0

try:
    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = cap.read()

            if not success:
                break

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = landmarker.detect(mp_image)

            # 8. Reserve 126 values for two hands:
            # 2 hands x 21 landmarks x 3 coordinates
            frame_features = np.zeros((2, 21, 3), dtype=np.float32)

            if result.hand_landmarks:
                frames_with_hands += 1

                # Handedness identifies left and right hands.
                # Place coordinates in a consistent slot.
                for landmarks, handedness in zip(
                    result.hand_landmarks,
                    result.handedness
                ):
                    hand_label = handedness[0].category_name

                    if hand_label == "Left":
                        hand_index = 0
                    elif hand_label == "Right":
                        hand_index = 1
                    else:
                        continue

                    coordinates = [
                        [point.x, point.y, point.z]
                        for point in landmarks
                    ]

                    frame_features[hand_index] = np.array(
                        coordinates, dtype=np.float32
                    )

            # Save one feature array per frame
            all_frames.append(frame_features.reshape(-1))
            frame_number += 1

            if frame_number % 25 == 0:
                print(f"Processed {frame_number} frames")

finally:
    cap.release()

# 9. Convert all frame features into one array
if not all_frames:
    raise RuntimeError("No frames were processed.")

features = np.stack(all_frames)

# 10. Save the extracted landmarks
np.save(output_path, features)

print("\n--- Extraction Summary ---")
print("Frames processed:", frame_number)
print("Frames with hands:", frames_with_hands)
print("Feature array shape:", features.shape)
print("Saved to:", output_path)
print("Extraction completed.")
