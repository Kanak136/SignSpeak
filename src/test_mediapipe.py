
import cv2
import mediapipe as mp
from pathlib import Path

# 1. Define the paths
VIDEO_DIR = Path(
    "data/raw/Video_Dataset/Video_Dataset/Switch"
)
MODEL_PATH = Path("models/hand_landmarker.task")

# 2. Find one video
video_files = list(VIDEO_DIR.glob("*.mp4"))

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

# 4. Configure MediaPipe's hand detector
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH.resolve())
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5
)

# 5. Read and process one frame
try:
    with HandLandmarker.create_from_options(options) as landmarker:
        success, frame = cap.read()

        if not success:
            raise RuntimeError(
                "Could not read a video frame."
            )

        # OpenCV reads BGR; MediaPipe expects an image.
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect(mp_image)

        # 6. Print the detection result
        if result.hand_landmarks:
            print("Hands detected:", len(result.hand_landmarks))

            for hand_number, landmarks in enumerate(
                result.hand_landmarks, start=1
            ):
                print(
                    f"Hand {hand_number}: "
                    f"{len(landmarks)} landmarks"
                )
        else:
            print("No hands detected in this frame.")

finally:
    cap.release()

print("MediaPipe test completed.")
