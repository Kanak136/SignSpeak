
import cv2
import mediapipe as mp
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

VIDEO_DIR = Path(
    "data/raw/Video_Dataset/Video_Dataset/Switch"
)

MODEL_PATH = Path("models/hand_landmarker.task")

OUTPUT_DIR = Path("outputs/handedness_diagnostic")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. SELECT A VIDEO
# --------------------------------------------------

video_files = sorted(VIDEO_DIR.glob("*.mp4"))

if not video_files:
    raise FileNotFoundError("No MP4 videos found.")

if not MODEL_PATH.exists():
    raise FileNotFoundError("MediaPipe model not found.")

video_path = video_files[0]

print("Testing video:", video_path.name)


# --------------------------------------------------
# 3. OPEN VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if total_frames <= 0:
    raise RuntimeError("Video has no readable frames.")

# Select 8 frames across the video.
number_of_samples = min(8, total_frames)

sample_indices = [
    round(i * (total_frames - 1) / (number_of_samples - 1))
    if number_of_samples > 1 else 0
    for i in range(number_of_samples)
]


# --------------------------------------------------
# 4. CONFIGURE MEDIAPIPE
# --------------------------------------------------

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


# --------------------------------------------------
# 5. DETECT AND VISUALISE HANDEDNESS
# --------------------------------------------------

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        for frame_number in sample_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

            success, frame = cap.read()

            if not success:
                print("Could not read frame:", frame_number)
                continue

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = landmarker.detect(mp_image)

            print(f"\nFrame {frame_number}")
            print("Hands detected:", len(result.hand_landmarks))

            for hand_index, (landmarks, handedness) in enumerate(
                zip(result.hand_landmarks, result.handedness)
            ):

                label = handedness[0].category_name
                confidence = handedness[0].score

                print(
                    f"Hand {hand_index + 1}: "
                    f"{label}, confidence={confidence:.3f}"
                )

                # Draw all 21 landmark points.
                for point in landmarks:
                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        3,
                        (0, 255, 0),
                        -1
                    )

                # Mark the wrist landmark.
                wrist = landmarks[0]

                wrist_x = int(wrist.x * frame.shape[1])
                wrist_y = int(wrist.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (wrist_x, wrist_y),
                    8,
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"{label} ({confidence:.2f})",
                    (wrist_x, max(25, wrist_y - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

            # Save annotated frame.
            output_path = (
                OUTPUT_DIR / f"frame_{frame_number}.jpg"
            )

            cv2.imwrite(str(output_path), frame)

            print("Saved:", output_path)

finally:
    cap.release()

print("\n========== DIAGNOSTIC COMPLETE ==========")
print("Annotated frames saved in:", OUTPUT_DIR)
