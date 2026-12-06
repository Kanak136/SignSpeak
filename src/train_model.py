
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from model import build_bilstm_model


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "outputs" / "processed" / "sequence_224"

MODEL_DIR = ROOT_DIR / "outputs" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TRAINING CONFIGURATION
# --------------------------------------------------

EPOCHS = 50
BATCH_SIZE = 32
RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)


# --------------------------------------------------
# 3. LOAD TRAINING AND VALIDATION DATA
# --------------------------------------------------

print("\n========== LOADING DATASET ==========")

X_train = np.load(DATA_DIR / "train_X.npy")
y_train = np.load(DATA_DIR / "train_y.npy")

X_val = np.load(DATA_DIR / "validation_X.npy")
y_val = np.load(DATA_DIR / "validation_y.npy")

print("Training input shape:", X_train.shape)
print("Training labels shape:", y_train.shape)

print("Validation input shape:", X_val.shape)
print("Validation labels shape:", y_val.shape)


# --------------------------------------------------
# 4. BUILD MODEL
# --------------------------------------------------

print("\n========== BUILDING MODEL ==========")

model = build_bilstm_model(
    sequence_length=224,
    num_features=126,
    num_classes=61
)

model.summary()


# --------------------------------------------------
# 5. DEFINE CALLBACKS
# --------------------------------------------------

callbacks = [

    # Save the model with the lowest validation loss
    tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_DIR / "best_bilstm.keras",
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    # Stop training if validation loss does not improve
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    # Reduce learning rate when validation loss stops improving
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001,
        verbose=1
    )
]


# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

print("\n========== STARTING MODEL TRAINING ==========")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)


# --------------------------------------------------
# 7. SAVE TRAINING HISTORY
# --------------------------------------------------

history_path = MODEL_DIR / "training_history.json"

with open(history_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
        file,
        indent=4
    )


# --------------------------------------------------
# 8. SAVE FINAL TRAINED MODEL
# --------------------------------------------------

model.save(MODEL_DIR / "final_bilstm.keras")


# --------------------------------------------------
# 9. DISPLAY TRAINING SUMMARY
# --------------------------------------------------

best_loss_epoch = int(np.argmin(history.history["val_loss"]))

print("\n========== TRAINING COMPLETE ==========")

print("Best epoch based on validation loss:", best_loss_epoch + 1)

print(
    "Validation accuracy at best-loss epoch:",
    f"{history.history['val_accuracy'][best_loss_epoch]:.4f}"
)

print(
    "Best validation loss:",
    f"{history.history['val_loss'][best_loss_epoch]:.4f}"
)

print("Best model:", MODEL_DIR / "best_bilstm.keras")
print("Final model:", MODEL_DIR / "final_bilstm.keras")
print("Training history:", history_path)
