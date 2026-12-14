"""Predict the sign in a video, using your already trained model. No training needed.

One video:     python src/predict_video.py --video "path/to/video.mp4"
A folder:      python src/predict_video.py --video "path/to/folder"
Folder whose subfolders are named after the words (checks accuracy for you):
               python src/predict_video.py --video "data/my_test" --labeled
"""
import argparse, json, re
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from train_signspeak import featurize


def extract(video, landmarker):
    """Same extraction rules as extract_dataset_landmarks.py (slot 0 = Left, 1 = Right)."""
    cap = cv2.VideoCapture(str(video))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        f = np.zeros((2, 21, 3), np.float32)
        for lm, hd in zip(res.hand_landmarks or [], res.handedness or []):
            idx = {"Left": 0, "Right": 1}.get(hd[0].category_name)
            if idx is not None:
                f[idx] = [[p.x, p.y, p.z] for p in lm]
        frames.append(f.reshape(-1))
    cap.release()
    if not frames or not w or not h:
        raise IOError(f"cannot read {video}")
    return np.stack(frames), w / h


def clean(name):
    return re.sub(r"^\d+\s*[.)_-]\s*", "", name).strip().replace(" ", "_").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="outputs/models/signspeak_local_seed42.keras")
    ap.add_argument("--classes", default="outputs/models/signspeak_classes.json")
    ap.add_argument("--hand_model", default="models/hand_landmarker.task")
    ap.add_argument("--threshold", type=float, default=0.60,
                    help="below this confidence the answer is 'not sure'")
    ap.add_argument("--labeled", action="store_true",
                    help="parent folder name = true word; prints accuracy")
    a = ap.parse_args()

    classes = json.load(open(a.classes))
    names = [clean(c) for c in classes]
    model = tf.keras.models.load_model(a.model)

    root = Path(a.video)
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.suffix.lower() in (".mov", ".mp4", ".avi", ".mkv"))
    if not files:
        raise SystemExit("No videos found.")

    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(Path(a.hand_model).resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2, min_hand_detection_confidence=0.5)

    right = seen = 0
    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as lmk:
        for v in files:
            lm, aspect = extract(v, lmk)
            with_hands = np.mean(np.any(lm != 0, axis=1))
            if with_hands < 0.1:
                print(f"{v.name}: hands were almost never detected - cannot predict.")
                continue
            p = model.predict(featurize(lm, aspect, "local")[None], verbose=0)[0]
            top = np.argsort(p)[::-1][:3]
            best = classes[top[0]] if p[top[0]] >= a.threshold else "NOT SURE"
            line = ", ".join(f"{classes[i]} {p[i]:.0%}" for i in top)
            tail = ""
            if a.labeled:
                seen += 1
                ok = clean(v.parent.name) == names[top[0]]
                right += ok
                tail = "  ✓" if ok else f"  ✗ (expected {v.parent.name})"
            print(f"{v.name}: {best}   [{line}]{tail}")
    if a.labeled and seen:
        print(f"\nCorrect: {right}/{seen} = {right / seen:.0%}")


if __name__ == "__main__":
    main()