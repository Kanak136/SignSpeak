"""SignSpeak AI: BiLSTM + attention on MediaPipe hand landmarks (TensorFlow/Keras).

Ideas (wrist-local hand shape, velocity, fixed-length resampling, attention pooling)
adapted from Ishara, https://github.com/pajiala99/ishara (MIT License,
(c) 2026 Hardik Pajiala, Khushi Dangi and Geetika Parakh). Cite it in the report.

Reads outputs/landmarks_full/<split>/<label>/<video>.npz as written by
extract_dataset_landmarks.py. Run from the project root (video_path is used to
read each video's width and height).

Run:  python src/train_signspeak.py --features raw
      python src/train_signspeak.py --features local
      add --test only for the configuration you picked on validation
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

SEQ_LEN = 64


def augment(x, aspect, rng):
    """x: (T,126) raw. Small speed, rotation, shift and noise jitter. No mirroring."""
    n = max(8, int(len(x) * rng.uniform(0.8, 1.2)))
    x = x[np.round(np.linspace(0, len(x) - 1, n)).astype(int)]
    h = x.reshape(n, 2, 21, 3).copy()
    present = np.any(h != 0, axis=(2, 3), keepdims=True)
    t = np.deg2rad(rng.uniform(-10, 10))
    px, py = (h[..., 0] - 0.5) * aspect, h[..., 1] - 0.5
    h[..., 0] = (np.cos(t) * px - np.sin(t) * py) / aspect + 0.5
    h[..., 1] = np.sin(t) * px + np.cos(t) * py + 0.5
    h[..., :2] += rng.uniform(-0.05, 0.05, 2)
    h += rng.normal(0, 0.003, h.shape)
    return (h * present).reshape(n, 126)


def featurize(x, aspect, mode):
    h = x.reshape(len(x), 2, 21, 3).astype(np.float32).copy()
    present = np.any(h != 0, axis=(2, 3))                      # (T,2)
    if mode == "local":
        h[..., 0] *= aspect                                    # same units for x and y
        h[..., 2] *= aspect
        loc = h - h[:, :, :1]                                  # hand shape
        size = np.linalg.norm(loc[:, :, 9, :2], axis=-1)       # wrist -> middle knuckle
        loc /= np.where(size < 1e-3, 1.0, size)[:, :, None, None]
        wrist = h[:, :, 0, :2]                                 # keeps hand location
        f = np.concatenate([loc.reshape(len(x), -1), wrist.reshape(len(x), -1),
                            present], axis=1)
    else:
        f = h.reshape(len(x), -1)
    src, dst = np.linspace(0, 1, len(f)), np.linspace(0, 1, SEQ_LEN)
    f = np.stack([np.interp(dst, src, c) for c in f.T], axis=1)
    if mode == "local":
        f = np.concatenate([f, np.diff(f, axis=0, prepend=f[:1])], axis=1)  # velocity
    return f.astype(np.float32)


def load(rows, classes, mode, copies=0, seed=42):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for r in rows:
        raw, aspect = r["landmarks"], r["aspect"]
        for k in range(1 + copies):
            X.append(featurize(raw if k == 0 else augment(raw, aspect, rng), aspect, mode))
            y.append(classes.index(r["label"]))
    return np.stack(X), np.array(y)


def read(data_dir):
    rows = []
    for p in sorted(Path(data_dir).glob("*/*/*.npz")):
        with np.load(p) as z:
            video = str(z["video_path"])
            cap = cv2.VideoCapture(video)
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            if not w or not h:
                raise IOError(f"cannot read video size: {video}")
            rows.append({"landmarks": z["landmarks"], "aspect": w / h,
                         "label": str(z["label"]), "split": str(z["split"])})
    return rows


def build(n_features, n_classes):
    inp = layers.Input((SEQ_LEN, n_features))
    x = layers.LayerNormalization()(inp)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    score = layers.Dense(64, activation="tanh")(x)
    weights = layers.Softmax(axis=1)(layers.Dense(1)(score))   # attention over time
    pooled = layers.Flatten()(layers.Dot(axes=1)([weights, x]))
    out = layers.Dense(n_classes, activation="softmax")(layers.Dropout(0.3)(pooled))
    return tf.keras.Model(inp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/landmarks_full")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--features", choices=["raw", "local"], default="raw")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(a.seed)

    rows = read(a.data)
    classes = sorted({r["label"] for r in rows})
    part = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    Xtr, ytr = load(part["train"], classes, a.features, copies=3, seed=a.seed)
    Xva, yva = load(part["validation"], classes, a.features)

    model = build(Xtr.shape[2], len(classes))
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(1e-3, weight_decay=1e-4, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(5, name="top5")])
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epochs, batch_size=32,
              callbacks=[
                  tf.keras.callbacks.EarlyStopping("val_loss", patience=12,
                                                   restore_best_weights=True),
                  tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=5)])

    name = "test" if a.test else "validation"
    Xte, yte = load(part["test"], classes, a.features) if a.test else (Xva, yva)
    prob = model.predict(Xte)
    pred = prob.argmax(1)
    f1 = []
    for c in range(len(classes)):
        tp = np.sum((pred == c) & (yte == c))
        denom = np.sum(pred == c) + np.sum(yte == c)
        if np.sum(yte == c):
            f1.append(2 * tp / denom)
    top5 = np.mean([t in np.argsort(p)[-5:] for p, t in zip(prob, yte)])
    print(f"{name.upper()} top1={np.mean(pred == yte):.3f} top5={top5:.3f} macroF1={np.mean(f1):.3f}")

    out_dir = Path("outputs/models")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / f"signspeak_{a.features}_seed{a.seed}.keras")
    json.dump(classes, open(out_dir / "signspeak_classes.json", "w"))


if __name__ == "__main__":
    main()