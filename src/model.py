
import tensorflow as tf
from tensorflow.keras import layers, models


def build_bilstm_model(
    sequence_length=224,
    num_features=126,
    num_classes=61
):
    """
    Builds a Bidirectional LSTM model for
    isolated Indian Sign Language recognition.
    """

    model = models.Sequential([
        # Input: 224 frames, 126 features per frame
        layers.Input(shape=(sequence_length, num_features)),

        # Bidirectional LSTM layer
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=False)
        ),

        # Dropout to reduce overfitting
        layers.Dropout(0.3),

        # Fully connected layer
        layers.Dense(64, activation="relu"),

        # Output: probability for each of the 61 classes
        layers.Dense(num_classes, activation="softmax")
    ])

    # Configure model training
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_bilstm_model()

    print("\n========== BILSTM MODEL SUMMARY ==========\n")

    model.summary()

    print("\nModel created successfully!")
