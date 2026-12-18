"""SignSpeak AI - live webcam recognition.

Run from the project root:   python src/live_webcam.py --speak
Keys:  c = clear sentence   m = mute/unmute   q = quit

How it works: the last --window frames are kept (a sliding window). Every --stride
frames the model looks at that window and guesses a word. A word is accepted only
when it is confident enough (--threshold) and guessed --hold times in a row.
Hands are not mirrored for the model (the same as in training); only the picture
on screen is mirrored.
"""
import argparse
import json
import threading
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from train_signspeak import featurize


class Decider:
    """Turns a stream of predictions into accepted words."""

    def __init__(self, threshold, hold):
        self.threshold, self.hold = threshold, hold
        self.streak_word, self.streak = "", 0
        self.sentence = []

    def update(self, word, conf):
        """Returns the word if it was just accepted, otherwise None."""
        if conf < self.threshold:
            self.streak_word, self.streak = "", 0
            return None
        self.streak = self.streak + 1 if word == self.streak_word else 1
        self.streak_word = word
        if self.streak == self.hold and (not self.sentence or self.sentence[-1] != word):
            self.sentence.append(word)
            return word
        return None


def speak(text):
    def run():
        try:
            import pyttsx3  # optional:  pip install pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()


def frame_landmarks(lmk, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    f = np.zeros((2, 21, 3), np.float32)
    for lm, hd in zip(res.hand_landmarks or [], res.handedness or []):
        idx = {"Left": 0, "Right": 1}.get(hd[0].category_name)
        if idx is not None:
            f[idx] = [[p.x, p.y, p.z] for p in lm]
    return f.reshape(-1)


def draw(frame, label, conf, threshold, sentence, muted):
    h, w = frame.shape[:2]
    live = conf >= threshold and label != "..."
    colour = (120, 200, 20) if live else (150, 150, 150)
    cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 30), -1)
    cv2.putText(frame, label.replace("_", " ").upper(), (20, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)
    cv2.putText(frame, f"{conf * 100:4.0f}%", (w - 110, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
    cv2.rectangle(frame, (0, h - 80), (w, h), (30, 30, 30), -1)
    text = " ".join(s.replace("_", " ") for s in sentence) or "(start signing)"
    cv2.putText(frame, text[-55:], (20, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
    cv2.putText(frame, f"voice: {'OFF' if muted else 'ON'}   c clear   m mute   q quit",
                (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/models/signspeak_local_seed42.keras")
    ap.add_argument("--classes", default="outputs/models/signspeak_classes.json")
    ap.add_argument("--hand_model", default="models/hand_landmarker.task")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--window", type=int, default=75, help="frames in the sliding window")
    ap.add_argument("--stride", type=int, default=6, help="predict every N frames")
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--hold", type=int, default=2)
    ap.add_argument("--speak", action="store_true")
    a = ap.parse_args()

    classes = json.load(open(a.classes))
    model = tf.keras.models.load_model(a.model)
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(a.hand_model).resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2, min_hand_detection_confidence=0.5)

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera.")
    aspect = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    buf = deque(maxlen=a.window)
    decider = Decider(a.threshold, a.hold)
    label, conf, i, muted = "...", 0.0, 0, not a.speak

    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as lmk:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            buf.append(frame_landmarks(lmk, frame))      # unmirrored frame, like training
            if len(buf) == a.window and i % a.stride == 0:
                window = np.stack(buf)
                if np.mean(np.any(window != 0, axis=1)) < 0.3:   # hands mostly absent
                    label, conf = "...", 0.0
                    decider.update("", 0.0)
                else:
                    prob = model.predict(featurize(window, aspect, "local")[None],
                                         verbose=0)[0]
                    k = int(prob.argmax())
                    conf = float(prob[k])
                    label = classes[k] if conf >= a.threshold else "..."
                    word = decider.update(classes[k], conf)
                    if word and not muted:
                        speak(word.replace("_", " "))
            cv2.imshow("SignSpeak AI", draw(cv2.flip(frame, 1), label, conf,
                                            a.threshold, decider.sentence, muted))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                decider.sentence.clear()
            if key == ord("m"):
                muted = not muted
            i += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()