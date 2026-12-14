"""Add new words (e.g. the Adjectives folders) to the SignSpeak AI dataset.

Put one folder per word under data/new_words, for example
  data/new_words/1. loud/MVI_5177.mov
  data/new_words/2. quiet/MVI_5257.mov
Run from the project root:
  python src/add_new_words.py --videos data/new_words

For every video it saves landmarks into outputs/landmarks_full/<split>/<Word>/<video>.npz,
the same format as extract_dataset_landmarks.py, so train_signspeak.py picks the new
words up automatically.

Splitting: videos with consecutive numbers (MVI_5177, MVI_5178, MVI_5179) are one
recording session, so they always stay together in the same split (no leakage).
"""
import argparse, random, re
from itertools import groupby
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np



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


def clean_label(folder):
    """'1. loud' -> 'Loud'"""
    return re.sub(r"^\d+\s*[.)_-]\s*", "", folder).strip().replace(" ", "_").title()


def make_groups(videos):
    """Group videos whose numbers are consecutive (same session)."""
    def num(p):
        m = re.search(r"(\d+)$", p.stem)
        return int(m.group(1)) if m else None

    numbered = sorted((v for v in videos if num(v) is not None), key=num)
    groups = []
    run = []
    for v in numbered:
        if run and num(v) != num(run[-1]) + 1:
            groups.append(run)
            run = []
        run.append(v)
    if run:
        groups.append(run)
    groups += [[v] for v in videos if num(v) is None]
    out = []
    for g in groups:                         # a very long run is cut into sessions of 3
        out += [g[i:i + 3] for i in range(0, len(g), 3)] if len(g) > 6 else [g]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", default="outputs/landmarks_full")
    ap.add_argument("--hand_model", default="models/hand_landmarker.task")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(Path(a.hand_model).resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2, min_hand_detection_confidence=0.5)
    lmk = None

    for folder in sorted(p for p in Path(a.videos).iterdir() if p.is_dir()):
        label = clean_label(folder.name)
        vids = [p for p in folder.iterdir()
                if p.suffix.lower() in (".mov", ".mp4", ".avi", ".mkv")]
        groups = make_groups(vids)
        rng.shuffle(groups)
        n = len(groups)
        n_val = max(1, round(0.15 * n)) if n >= 3 else 0
        n_test = n_val
        split_of = {}
        for i, g in enumerate(groups):
            s = "validation" if i < n_val else "test" if i < n_val + n_test else "train"
            for v in g:
                split_of[v] = s
        counts = {s: sum(1 for x in split_of.values() if x == s)
                  for s in ("train", "validation", "test")}
        print(f"{label}: {len(vids)} videos in {n} sessions -> {counts}")
        if n < 4:
            print(f"  WARNING: only {n} sessions for {label}; the split will be tiny.")

        for v in vids:
            out = Path(a.out) / split_of[v] / label / f"{v.stem}.npz"
            if out.exists():
                continue
            if lmk is None:
                lmk = mp.tasks.vision.HandLandmarker.create_from_options(opts)
            lm, _ = extract(v, lmk)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out, landmarks=lm, hand_detected=np.any(lm.reshape(len(lm), 2, -1) != 0, axis=2),
                label=label, group=f"{label}_{v.stem}", split=split_of[v], video_path=str(v))
            print("  saved", out)

    if lmk is not None:
        lmk.close()
    print("\nDone. Now run: python src/train_signspeak.py --features local")


if __name__ == "__main__":
    main()