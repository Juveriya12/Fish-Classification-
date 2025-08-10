"""
Train a CNN from scratch on existing train/val/test data folders.
Saves the best model to models/best_cnn.h5 and outputs evaluation metrics.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import itertools
import json
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import classification_report, confusion_matrix

# Import updated generator function & class list path
from data_preprocessing import get_generators, CLASS_INDICES_PATH

# CONFIG
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = MODEL_DIR / "best_cnn.h5"
IMAGE_SIZE = (224, 224)
EPOCHS = 5  # Reduced for faster testing
LEARNING_RATE = 1e-3

def build_cnn(input_shape=(224, 224, 3), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def plot_history(history):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.legend(); plt.title("Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.legend(); plt.title("Loss")

    plt.tight_layout()
    plt.savefig(MODEL_DIR / "cnn_training_history.png")
    plt.close()

def plot_confusion_matrix(cm, classes, normalize=False):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=90)
    plt.yticks(ticks, classes)
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "cnn_confusion_matrix.png")
    plt.close()

def main():
    # Get generators
    train_gen, val_gen, test_gen = get_generators()
    num_classes = train_gen.num_classes

    # Load class names
    if CLASS_INDICES_PATH.exists():
        with open(CLASS_INDICES_PATH, "r") as f:
            class_names = json.load(f)
    else:
        class_names = list(train_gen.class_indices.keys())

    # Build and train model
    model = build_cnn(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), num_classes=num_classes)
    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint(str(BEST_MODEL_PATH), monitor="val_loss", save_best_only=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
    ]

    history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=cb_list)

    # Save plots
    plot_history(history)

    # Evaluate
    best_model = tf.keras.models.load_model(BEST_MODEL_PATH)
    preds = best_model.predict(test_gen)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes

    report = classification_report(y_true, y_pred, target_names=class_names)
    with open(MODEL_DIR / "cnn_classification_report.txt", "w") as f:
        f.write(report)
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names)

if __name__ == "__main__":
    main()
