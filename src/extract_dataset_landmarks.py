
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SPLIT_CSV = Path("outputs/dataset_split.csv")
MODEL_PATH = Path("models/hand_landmarker.task")
OUTPUT_DIR = Path("outputs/landmarks_full")

# Start with five videos for testing.
# Change to None only after the test succeeds.
MAX_VIDEOS = None

# --------------------------------------------------
# 2. Check required files
# --------------------------------------------------

if not SPLIT_CSV.exists():
    raise FileNotFoundError(f"Split file not found: {SPLIT_CSV}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

df = pd.read_csv(SPLIT_CSV)

required_columns = {
    "label", "group", "video_path", "split"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Dataset split CSV must contain: {required_columns}"
    )

if MAX_VIDEOS is not None:
    df = df.head(MAX_VIDEOS)

print("Videos selected:", len(df))
print("Output directory:", OUTPUT_DIR)

# --------------------------------------------------
# 3. Configure MediaPipe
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
# 4. Process videos
# --------------------------------------------------

successful_videos = 0
failed_videos = []
total_frames_processed = 0

with HandLandmarker.create_from_options(options) as landmarker:

    for row_number, row in enumerate(
        df.itertuples(index=False), start=1
    ):
        video_path = Path(row.video_path)

        output_path = (
            OUTPUT_DIR
            / str(row.split)
            / str(row.label)
            / f"{video_path.stem}.npz"
        )

        print(
            f"\n[{row_number}/{len(df)}] "
            f"Processing: {video_path.name}"
        )

        # Skip already completed files when rerunning.
        if output_path.exists():
            try:
                with np.load(output_path) as saved:
                    if (
                        "landmarks" in saved.files
                        and "hand_detected" in saved.files
                    ):
                        print("Already processed; skipping.")
                        successful_videos += 1
                        continue
            except Exception:
                pass

        if not video_path.exists():
            print("ERROR: Video file not found.")
            failed_videos.append({
                "video_path": str(video_path),
                "error": "Video file not found"
            })
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print("ERROR: Could not open video.")
            failed_videos.append({
                "video_path": str(video_path),
                "error": "Could not open video"
            })
            continue

        frame_features = []
        frame_hand_masks = []

        try:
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

                # Two hands, 21 landmarks, three coordinates.
                features = np.zeros(
                    (2, 21, 3), dtype=np.float32
                )

                # True means that hand was detected in this frame.
                detected = np.zeros(2, dtype=bool)

                if result.hand_landmarks:
                    for landmarks, handedness in zip(
                        result.hand_landmarks,
                        result.handedness
                    ):
                        hand_label = (
                            handedness[0].category_name
                        )

                        if hand_label == "Left":
                            hand_index = 0
                        elif hand_label == "Right":
                            hand_index = 1
                        else:
                            continue

                        coordinates = np.array(
                            [
                                [point.x, point.y, point.z]
                                for point in landmarks
                            ],
                            dtype=np.float32
                        )

                        features[hand_index] = coordinates
                        detected[hand_index] = True

                frame_features.append(features.reshape(-1))
                frame_hand_masks.append(detected)

            if not frame_features:
                raise ValueError("No readable frames found")

            # Create the output folder and save the data.
            output_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            landmarks_array = np.stack(frame_features)
            detection_array = np.stack(frame_hand_masks)

            np.savez_compressed(
                output_path,
                landmarks=landmarks_array,
                hand_detected=detection_array,
                label=str(row.label),
                group=str(row.group),
                split=str(row.split),
                video_path=str(video_path)
            )

            successful_videos += 1
            total_frames_processed += len(landmarks_array)

            print("Frames:", len(landmarks_array))
            print("Feature shape:", landmarks_array.shape)
            print("Saved:", output_path)

        except Exception as error:
            print("ERROR:", error)

            failed_videos.append({
                "video_path": str(video_path),
                "error": str(error)
            })

        finally:
            cap.release()

# --------------------------------------------------
# 5. Save a failure report and print summary
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

failure_report = OUTPUT_DIR / "failed_videos.csv"

pd.DataFrame(
    failed_videos,
    columns=["video_path", "error"]
).to_csv(failure_report, index=False)

print("\n========== EXTRACTION SUMMARY ==========")
print("Videos selected:", len(df))
print("Successful videos:", successful_videos)
print("Failed videos:", len(failed_videos))
print("Frames processed this run:", total_frames_processed)
print("Failure report:", failure_report)
print("Extraction run completed.")
