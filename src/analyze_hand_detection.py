
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "outputs" / "landmarks_full"
OUTPUT_DIR = ROOT_DIR / "outputs" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

splits = ["train", "validation", "test"]

# --------------------------------------------------
# 2. ANALYSE EVERY EXTRACTED VIDEO
# --------------------------------------------------

results = []

for split in splits:

    split_dir = DATA_DIR / split

    if not split_dir.exists():
        print("Missing split:", split)
        continue

    print(f"\nAnalysing {split} split...")

    for class_dir in sorted(split_dir.iterdir()):

        if not class_dir.is_dir():
            continue

        label = class_dir.name

        for file_path in class_dir.glob("*.npz"):

            try:
                with np.load(file_path) as data:

                    if "hand_detected" not in data.files:
                        print("Missing hand mask:", file_path)
                        continue

                    mask = data["hand_detected"].astype(bool)

                if mask.ndim != 2 or mask.shape[1] != 2:
                    print("Invalid hand mask:", file_path)
                    continue

                total_frames = len(mask)

                left_detected = mask[:, 0]
                right_detected = mask[:, 1]

                both_detected = (
                    left_detected & right_detected
                )

                only_left = (
                    left_detected & ~right_detected
                )

                only_right = (
                    ~left_detected & right_detected
                )

                neither_detected = (
                    ~left_detected & ~right_detected
                )

                results.append({
                    "split": split,
                    "class": label,
                    "video": file_path.name,
                    "total_frames": total_frames,
                    "both_detected": int(np.sum(both_detected)),
                    "only_left": int(np.sum(only_left)),
                    "only_right": int(np.sum(only_right)),
                    "neither_detected": int(np.sum(neither_detected))
                })

            except Exception as error:
                print("Error reading:", file_path, error)

# --------------------------------------------------
# 3. CREATE VIDEO-LEVEL REPORT
# --------------------------------------------------

if not results:
    raise RuntimeError("No valid landmark files were analysed.")

df = pd.DataFrame(results)

video_report = OUTPUT_DIR / "hand_detection_video_report.csv"

df.to_csv(video_report, index=False)

# --------------------------------------------------
# 4. CREATE CLASS-LEVEL SUMMARY
# --------------------------------------------------

summary = (
    df.groupby("class")
    .agg(
        videos=("video", "count"),
        total_frames=("total_frames", "sum"),
        both_detected=("both_detected", "sum"),
        only_left=("only_left", "sum"),
        only_right=("only_right", "sum"),
        neither_detected=("neither_detected", "sum")
    )
    .reset_index()
)

summary["both_hands_rate"] = (
    summary["both_detected"] / summary["total_frames"] * 100
)

summary["no_hand_rate"] = (
    summary["neither_detected"] / summary["total_frames"] * 100
)

summary["left_only_rate"] = (
    summary["only_left"] / summary["total_frames"] * 100
)

summary["right_only_rate"] = (
    summary["only_right"] / summary["total_frames"] * 100
)

summary = summary.sort_values("no_hand_rate", ascending=False)

summary_path = OUTPUT_DIR / "hand_detection_class_summary.csv"

summary.to_csv(summary_path, index=False)

# --------------------------------------------------
# 5. PRINT OVERALL RESULTS
# --------------------------------------------------

total_frames = int(df["total_frames"].sum())
both = int(df["both_detected"].sum())
left_only = int(df["only_left"].sum())
right_only = int(df["only_right"].sum())
neither = int(df["neither_detected"].sum())

print("\n========== OVERALL HAND DETECTION ==========")

print("Videos analysed:", len(df))
print("Total frames:", total_frames)

print(
    f"Both hands detected: {both} "
    f"({both / total_frames * 100:.2f}%)"
)

print(
    f"Only Left detected: {left_only} "
    f"({left_only / total_frames * 100:.2f}%)"
)

print(
    f"Only Right detected: {right_only} "
    f"({right_only / total_frames * 100:.2f}%)"
)

print(
    f"No hands detected: {neither} "
    f"({neither / total_frames * 100:.2f}%)"
)

# --------------------------------------------------
# 6. SHOW CLASSES WITH MOST MISSING DETECTIONS
# --------------------------------------------------

print("\n========== CLASSES WITH MOST MISSING HANDS ==========")

print(
    summary[
        ["class", "videos", "no_hand_rate", "both_hands_rate"]
    ].head(15).to_string(index=False)
)

print("\nReports saved:")
print(video_report)
print(summary_path)
