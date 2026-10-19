from pathlib import Path
import pandas as pd 
import cv2

DATASET_DIR = Path("data/raw/Video_Dataset")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR.resolve()}"
    )
print("Dataset folder found!")
print("Dataset location:", DATASET_DIR.resolve())