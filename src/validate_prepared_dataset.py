
from pathlib import Path
import json
import numpy as np

DATA_DIR = Path("outputs/processed/sequence_224")

EXPECTED_SHAPES = {
    "train": (2538, 224, 126),
    "validation": (546, 224, 126),
    "test": (546, 224, 126),
}

print("========== PREPARED DATASET VALIDATION ==========")

# Load the class mapping
with open(DATA_DIR / "classes.json", "r", encoding="utf-8") as file:
    classes = json.load(file)

print(f"\nNumber of classes: {len(classes)}")

assert len(classes) == 61, "Expected 61 classes"

for split, expected_shape in EXPECTED_SHAPES.items():
    print(f"\nChecking {split} dataset...")

    X = np.load(DATA_DIR / f"{split}_X.npy", mmap_mode="r")
    y = np.load(DATA_DIR / f"{split}_y.npy", mmap_mode="r")

    print("Input shape:", X.shape)
    print("Label shape:", y.shape)
    print("Input dtype:", X.dtype)
    print("Label dtype:", y.dtype)

    assert X.shape == expected_shape, "Incorrect input shape"
    assert y.shape == (expected_shape[0],), "Incorrect label shape"
    assert X.dtype == np.float32, "Input must be float32"
    assert np.issubdtype(y.dtype, np.integer), "Labels must be integers"

    assert np.isfinite(X).all(), "Non-finite values found in input"
    assert y.min() >= 0, "Negative label found"
    assert y.max() < len(classes), "Label outside class range"

    print(f"{split}: PASSED")

print("\n========== VALIDATION COMPLETE ==========")
print("All prepared datasets passed validation.")
