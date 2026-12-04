
from pathlib import Path
import json
import numpy as np

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path("outputs/landmarks_full")
OUTPUT_DIR = Path("outputs/processed/sequence_224")

SEQUENCE_LENGTH = 224
SPLITS = ["train", "validation", "test"]


# --------------------------------------------------
# 2. FIND ALL DATASET FILES
# --------------------------------------------------

print("========== DATASET PREPARATION ==========")

split_files = {}

for split in SPLITS:
    files = sorted((ROOT / split).rglob("*.npz"))

    if not files:
        raise RuntimeError(f"No files found for {split}")

    split_files[split] = files

    print(f"{split}: {len(files)} videos")


# --------------------------------------------------
# 3. CREATE A CONSISTENT LABEL MAPPING
# --------------------------------------------------

all_labels = set()

for files in split_files.values():
    for file_path in files:

        with np.load(file_path, allow_pickle=False) as data:
            label = str(data["label"].item())

        all_labels.add(label)

# Sort labels so mapping is reproducible
classes = sorted(all_labels)

# Example: {"Bear": 0, "Break": 1, ...}
label_to_index = {
    label: index
    for index, label in enumerate(classes)
}

print("\nTotal classes:", len(classes))


# --------------------------------------------------
# 4. FUNCTION TO RESIZE A VIDEO SEQUENCE
# --------------------------------------------------

def resize_sequence(landmarks, target_length):
    """
    Uniformly samples frames to obtain a fixed-length
    sequence while preserving the original time order.
    """

    original_length = landmarks.shape[0]

    if original_length == 0:
        raise ValueError("Video contains zero frames")

    # Select evenly spaced frame indices
    indices = np.linspace(
        0,
        original_length - 1,
        target_length
    )

    indices = np.round(indices).astype(np.int64)

    # Return selected frames
    return landmarks[indices].astype(np.float32)


# --------------------------------------------------
# 5. PREPARE EACH DATASET SPLIT
# --------------------------------------------------

def prepare_split(split, files):

    print(f"\nPreparing {split} dataset...")

    X = np.empty(
        (len(files), SEQUENCE_LENGTH, 126),
        dtype=np.float32
    )

    y = np.empty(len(files), dtype=np.int64)

    for i, file_path in enumerate(files):

        with np.load(file_path, allow_pickle=False) as data:

            landmarks = data["landmarks"]
            label = str(data["label"].item())
            saved_split = str(data["split"].item())

            # Check that metadata matches the folder
            if saved_split != split:
                raise ValueError(
                    f"Split mismatch in {file_path}"
                )

            if label not in label_to_index:
                raise ValueError(
                    f"Unknown label: {label}"
                )

            if landmarks.ndim != 2 or landmarks.shape[1] != 126:
                raise ValueError(
                    f"Invalid landmark shape: {file_path}"
                )

            if not np.isfinite(landmarks).all():
                raise ValueError(
                    f"Non-finite landmark values: {file_path}"
                )

            # Convert variable-length video into
            # exactly 224 frames
            X[i] = resize_sequence(
                landmarks,
                SEQUENCE_LENGTH
            )

            # Convert sign name into a number
            y[i] = label_to_index[label]

        if (i + 1) % 250 == 0:
            print(f"Processed {i + 1}/{len(files)} videos")

    print(f"{split} input shape:", X.shape)
    print(f"{split} label shape:", y.shape)

    return X, y


# --------------------------------------------------
# 6. PREVENT ACCIDENTAL OVERWRITING
# --------------------------------------------------

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"\nOutput directory already exists: {OUTPUT_DIR}\n"
        "Move or back up the existing directory before "
        "creating a new preprocessing version."
    )

OUTPUT_DIR.mkdir(parents=True)


# --------------------------------------------------
# 7. PROCESS AND SAVE EACH SPLIT
# --------------------------------------------------

for split in SPLITS:

    X, y = prepare_split(split, split_files[split])

    # Save input sequences
    np.save(OUTPUT_DIR / f"{split}_X.npy", X)

    # Save numerical labels
    np.save(OUTPUT_DIR / f"{split}_y.npy", y)

    print(f"Saved {split} dataset successfully")


# --------------------------------------------------
# 8. SAVE CLASS MAPPING
# --------------------------------------------------

with open(
    OUTPUT_DIR / "classes.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        label_to_index,
        file,
        indent=4,
        ensure_ascii=False
    )


# --------------------------------------------------
# 9. SAVE PREPROCESSING METADATA
# --------------------------------------------------

metadata = {
    "sequence_length": SEQUENCE_LENGTH,
    "features_per_frame": 126,
    "number_of_classes": len(classes),
    "class_names": classes,
    "splits": {
        split: len(split_files[split])
        for split in SPLITS
    },
    "sampling_method": "uniform_temporal_sampling",
    "data_type": "float32",
    "label_type": "int64"
}

with open(
    OUTPUT_DIR / "preprocessing_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False
    )


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n========== PREPROCESSING COMPLETE ==========")

print("Total classes:", len(classes))
print("Sequence length:", SEQUENCE_LENGTH)
print("Features per frame: 126")

for split in SPLITS:
    print(
        f"{split}: {len(split_files[split])} videos"
    )

print("\nOutput directory:", OUTPUT_DIR)
print("Original landmark files remain unchanged.")
