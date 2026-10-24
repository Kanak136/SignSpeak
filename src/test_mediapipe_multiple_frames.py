
import cv2
import mediapipe as mp
from pathlib import Path

# 1. Define the video and model paths
VIDEO_DIR = Path(
    "data/raw/Video_Dataset/Video_Dataset/Switch"
)
MODEL_PATH = Path("models/hand_landmarker.task")

# 2. Find one video to test
video_files = sorted(VIDEO_DIR.glob("*.mp4"))

if not video_files:
    raise FileNotFoundError(
        f"No MP4 videos found in {VIDEO_DIR}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

video_path = video_files[0]
print("Testing video:", video_path.name)

# 3. Open the video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if total_frames == 0:
    cap.release()
    raise RuntimeError("The video contains no readable frames.")

print("Total frames in video:", total_frames)

# 4. Select up to 30 frames spread across the video
number_of_samples = min(30, total_frames)

sample_indices = [
    round(i * (total_frames - 1) / (number_of_samples - 1))
    if number_of_samples > 1
    else 0
    for i in range(number_of_samples)
]

# 5. Configure MediaPipe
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

# 6. Process the selected frames
frames_with_hands = 0
total_hands_detected = 0

try:
    with HandLandmarker.create_from_options(options) as landmarker:
        for frame_number in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            success, frame = cap.read()

            if not success:
                print(f"Could not read frame {frame_number}")
                continue

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = landmarker.detect(mp_image)
            hands_count = len(result.hand_landmarks)

            if hands_count > 0:
                frames_with_hands += 1
                total_hands_detected += hands_count

            print(
                f"Frame {frame_number}: "
                f"{hands_count} hand(s) detected"
            )

finally:
    cap.release()

# 7. Print the summary
frames_checked = len(sample_indices)

print("\n--- Detection Summary ---")
print("Frames checked:", frames_checked)
print("Frames with hands:", frames_with_hands)
print("Frames without hands:", frames_checked - frames_with_hands)
print("Total hand detections across sampled frames:", total_hands_detected)

if frames_checked > 0:
    detection_percentage = (
        frames_with_hands / frames_checked
    ) * 100
    print(f"Hand detection rate: {detection_percentage:.1f}%")

print("Multiple-frame test completed.")
