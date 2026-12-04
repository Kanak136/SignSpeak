
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "outputs" / "processed" / "sequence_224"

MODEL_PATH = ROOT_DIR / "outputs" / "models" / "best_bilstm.keras"

RESULT_DIR = ROOT_DIR / "outputs" / "evaluation"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD CLASS MAPPING
# --------------------------------------------------

with open(DATA_DIR / "classes.json", "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

class_names = sorted(class_mapping, key=class_mapping.get)

print("Total classes:", len(class_names))


# --------------------------------------------------
# 3. LOAD TEST DATASET
# --------------------------------------------------

print("\n========== LOADING TEST DATASET ==========")

X_test = np.load(DATA_DIR / "test_X.npy")
y_test = np.load(DATA_DIR / "test_y.npy")

print("Test input shape:", X_test.shape)
print("Test labels shape:", y_test.shape)


# --------------------------------------------------
# 4. LOAD BEST TRAINED MODEL
# --------------------------------------------------

print("\n========== LOADING BEST MODEL ==========")

model = tf.keras.models.load_model(MODEL_PATH)

print("Best Bi-LSTM model loaded successfully!")


# --------------------------------------------------
# 5. EVALUATE MODEL
# --------------------------------------------------

print("\n========== MODEL EVALUATION ==========")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=32,
    verbose=1
)

print("\nTest Loss:", round(float(test_loss), 4))
print("Test Accuracy:", f"{test_accuracy * 100:.2f}%")


# --------------------------------------------------
# 6. GENERATE PREDICTIONS
# --------------------------------------------------

print("\n========== GENERATING PREDICTIONS ==========")

probabilities = model.predict(
    X_test,
    batch_size=32,
    verbose=1
)

y_pred = np.argmax(probabilities, axis=1)

accuracy = accuracy_score(y_test, y_pred)

print("Prediction accuracy:", f"{accuracy * 100:.2f}%")


# --------------------------------------------------
# 7. CLASSIFICATION REPORT
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)

with open(
    RESULT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)


# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(class_names)))
)

np.savetxt(
    RESULT_DIR / "confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("Confusion matrix shape:", cm.shape)


# --------------------------------------------------
# 9. SAVE EVALUATION SUMMARY
# --------------------------------------------------

summary = {
    "model": "Bidirectional LSTM",
    "number_of_classes": len(class_names),
    "test_samples": len(y_test),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "classification_accuracy": float(accuracy)
}

with open(
    RESULT_DIR / "evaluation_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 10. COMPLETION MESSAGE
# --------------------------------------------------

print("\n========== EVALUATION COMPLETE ==========")

print("Test Accuracy:", f"{accuracy * 100:.2f}%")
print("Test Loss:", round(float(test_loss), 4))

print("\nResults saved in:", RESULT_DIR)
