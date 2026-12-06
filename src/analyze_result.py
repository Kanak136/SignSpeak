
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "outputs" / "processed" / "sequence_224"
RESULT_DIR = ROOT_DIR / "outputs" / "evaluation"
MODEL_DIR = ROOT_DIR / "outputs" / "models"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD CLASS NAMES AND CONFUSION MATRIX
# --------------------------------------------------

with open(DATA_DIR / "classes.json", "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

class_names = sorted(class_mapping, key=class_mapping.get)

cm = np.loadtxt(
    RESULT_DIR / "confusion_matrix.csv",
    delimiter=",",
    dtype=int
)

assert cm.shape == (len(class_names), len(class_names))

# Rows = actual classes; columns = predicted classes


# --------------------------------------------------
# 3. CALCULATE CLASS-WISE PERFORMANCE
# --------------------------------------------------

class_results = []

for i, class_name in enumerate(class_names):

    correct = int(cm[i, i])
    actual = int(cm[i, :].sum())
    predicted = int(cm[:, i].sum())

    recall = correct / actual if actual else 0
    precision = correct / predicted if predicted else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    class_results.append({
        "class": class_name,
        "correct": correct,
        "total": actual,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })


# Save class-wise results
with open(
    RESULT_DIR / "class_performance.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=class_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(class_results)


# --------------------------------------------------
# 4. FIND MOST CONFUSED CLASS PAIRS
# --------------------------------------------------

confusions = []

for actual_index in range(len(class_names)):

    for predicted_index in range(len(class_names)):

        if actual_index == predicted_index:
            continue

        count = int(cm[actual_index, predicted_index])

        if count > 0:
            confusions.append({
                "actual_class": class_names[actual_index],
                "predicted_class": class_names[predicted_index],
                "count": count
            })

confusions.sort(key=lambda item: item["count"], reverse=True)

with open(
    RESULT_DIR / "top_confusions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["actual_class", "predicted_class", "count"]
    )

    writer.writeheader()
    writer.writerows(confusions)


# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== LOWEST RECALL CLASSES ==========")

for item in sorted(class_results, key=lambda x: x["recall"])[:15]:

    print(
        f"{item['class']}: "
        f"Recall={item['recall']:.2f}, "
        f"F1={item['f1_score']:.2f}"
    )


print("\n========== MOST COMMON CONFUSIONS ==========")

for item in confusions[:15]:

    print(
        f"Actual: {item['actual_class']} -> "
        f"Predicted: {item['predicted_class']} "
        f"({item['count']} videos)"
    )


# --------------------------------------------------
# 6. LOAD TRAINING HISTORY
# --------------------------------------------------

with open(
    MODEL_DIR / "training_history.json",
    "r",
    encoding="utf-8"
) as file:

    history = json.load(file)

epochs = range(1, len(history["loss"]) + 1)


# --------------------------------------------------
# 7. PLOT TRAINING AND VALIDATION LOSS
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(epochs, history["loss"], label="Training Loss")
plt.plot(epochs, history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Bi-LSTM Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "loss_curve.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# 8. PLOT TRAINING AND VALIDATION ACCURACY
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(epochs, history["accuracy"], label="Training Accuracy")
plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Bi-LSTM Training and Validation Accuracy")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "accuracy_curve.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\n========== ANALYSIS COMPLETE ==========")

print("Class performance:", RESULT_DIR / "class_performance.csv")
print("Top confusions:", RESULT_DIR / "top_confusions.csv")
print("Loss curve:", RESULT_DIR / "loss_curve.png")
print("Accuracy curve:", RESULT_DIR / "accuracy_curve.png")
