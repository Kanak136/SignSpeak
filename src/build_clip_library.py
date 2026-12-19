"""Build the sign-clip library used by the reverse pipeline (speech -> sign).

For every word the model knows, this picks the best existing video from your dataset,
trims the idle parts before and after the sign, and saves a small standard-size .mp4:

    assets/sign_clips/<word>.mp4
    assets/sign_clips/index.json

Run from the project root (needs:  pip install imageio-ffmpeg):
    python src/build_clip_library.py

"Best" clip = not a tilted copy, hands visible in almost every frame, and a typical
length for that word.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

TILTS = ("_left_tilt", "_right_tilt")
ENCODE = ["-vf", "scale=640:480:force_original_aspect_ratio=decrease,"
                 "pad=640:480:(ow-iw)/2:(oh-ih)/2:color=black",
          "-r", "25", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "28",
          "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise SystemExit("ffmpeg not found. Run:  pip install imageio-ffmpeg")


def key_of(label):
    return label.replace("_", " ").strip().lower()


def collect(data_dir):
    """word key -> list of candidate clips"""
    words = {}
    for p in sorted(Path(data_dir).glob("*/*/*.npz")):
        with np.load(p) as z:
            lm = z["landmarks"]
            video = str(z["video_path"])
            label = str(z["label"])
        present = np.any(lm != 0, axis=1)
        words.setdefault(key_of(label), []).append({
            "label": label, "video": video, "frames": len(lm),
            "hands": float(present.mean()), "first": int(np.argmax(present)),
            "last": int(len(present) - 1 - np.argmax(present[::-1])),
            "tilt": Path(video).stem.endswith(TILTS), "present": bool(present.any())})
    return words


def pick(cands):
    good = [c for c in cands if c["present"] and Path(c["video"]).exists()]
    originals = [c for c in good if not c["tilt"]] or good
    if not originals:
        return None
    median = float(np.median([c["frames"] for c in originals]))
    return max(originals, key=lambda c: (round(c["hands"], 2), -abs(c["frames"] - median)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/landmarks_full")
    ap.add_argument("--out", default="assets/sign_clips")
    ap.add_argument("--classes", default="outputs/models/signspeak_classes.json")
    ap.add_argument("--margin", type=int, default=8, help="extra frames kept around the sign")
    a = ap.parse_args()

    ffmpeg = ffmpeg_exe()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    words = collect(a.data)
    if not words:
        raise SystemExit(f"No landmark files found in {a.data}")

    index, missing = {}, []
    for n, (key, cands) in enumerate(sorted(words.items()), 1):
        best = pick(cands)
        if best is None:
            missing.append(key)
            print(f"[{n}/{len(words)}] {key}: NO USABLE VIDEO")
            continue
        cap = cv2.VideoCapture(best["video"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        start = max(0, best["first"] - a.margin) / fps
        length = (min(best["frames"] - 1, best["last"] + a.margin) / fps) - start + 1 / fps
        target = out / (key.replace(" ", "_") + ".mp4")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", best["video"],
               "-ss", f"{start:.3f}", "-t", f"{length:.3f}", *ENCODE, str(target)]
        if subprocess.run(cmd).returncode != 0 or not target.exists():
            missing.append(key)
            print(f"[{n}/{len(words)}] {key}: ffmpeg failed")
            continue
        index[key] = {"label": best["label"], "file": target.as_posix(),
                      "seconds": round(length, 2), "source": best["video"]}
        print(f"[{n}/{len(words)}] {key}: {Path(best['video']).name}  ({length:.1f}s)")

    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"\nSaved {len(index)} clips to {out}")
    if missing:
        print("No clip for:", ", ".join(missing))
    if Path(a.classes).exists():
        known = {key_of(c) for c in json.load(open(a.classes))}
        lacking = sorted(known - set(index))
        if lacking:
            print("Words the model knows but without a clip:", ", ".join(lacking))


if __name__ == "__main__":
    main()