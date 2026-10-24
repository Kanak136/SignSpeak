
from pathlib import Path
import numpy as np
import csv

ROOT = Path("outputs/landmarks_full")
SPLITS = ["train", "validation", "test"]

total_files = 0
invalid_files = []
no_hand_files = []
total_frames = 0
frames_with_no_hands = 0
frames_with_hands = 0

for split in SPLITS:
    files = list((ROOT / split).rglob("*.npz"))
    split_frames = 0

    for file_path in files:
        total_files += 1

        try:
            with np.load(file_path, allow_pickle=False) as data:
                landmarks = data["landmarks"]
                hand_mask = data["hand_detected"]

                if (
                    landmarks.ndim != 2
                    or landmarks.shape[1] != 126
                    or hand_mask.shape != (landmarks.shape[0], 2)
                    or not np.isfinite(landmarks).all()
                ):
                    invalid_files.append(str(file_path))
                    continue

                detected = hand_mask.astype(bool).any(axis=1)

                total_frames += len(landmarks)
                split_frames += len(landmarks)
                frames_with_hands += int(detected.sum())
                frames_with_no_hands += int((~detected).sum())

                if not detected.any():
                    no_hand_files.append(str(file_path))

        except Exception as error:
            invalid_files.append(f"{file_path}: {error}")

    print(f"{split}: {len(files)} files, {split_frames} valid frames")

print("\n========== VALIDATION SUMMARY ==========")
print("Files found:", total_files)
print("Invalid files:", len(invalid_files))
print("Files with no detected hands:", len(no_hand_files))
print("Total valid frames:", total_frames)
print("Frames with at least one hand:", frames_with_hands)
print("Frames with no hands:", frames_with_no_hands)

if total_frames:
    print(
        "Frame hand-detection rate:",
        f"{frames_with_hands / total_frames * 100:.2f}%"
    )

if invalid_files:
    with open(
        ROOT / "invalid_landmarks.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["file_or_error"])
        writer.writerows([[item] for item in invalid_files])
    print("Invalid-file report: outputs/landmarks_full/invalid_landmarks.csv")

if no_hand_files:
    with open(
        ROOT / "no_hand_files.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["file"])
        writer.writerows([[item] for item in no_hand_files])
    print("No-hand report: outputs/landmarks_full/no_hand_files.csv")
