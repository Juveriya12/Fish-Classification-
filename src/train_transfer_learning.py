"""
Train ResNet50 transfer learning model on existing train/val/test folders.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools
import json
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Import updated generator function & class list path
from data_preprocessing import get_generators, CLASS_INDICES_PATH

# CONFIG
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
EPOCHS = 5              # Initial training
FINE_TUNE_EPOCHS = 2    # Fine-tuning
LEARNING_RATE_HEAD = 2e-3
LEARNING_RATE_FINE = 1e-5

# Import ResNet50
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep

MODEL_SPECS = {
    "resnet50": (ResNet50, resnet_prep, (224, 224)),
}

def plot_history(history, out_path):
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
    plt.savefig(out_path)
    plt.close()

def plot_confusion_matrix(cm, classes, out_path):
    plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=90)
    plt.yticks(ticks, classes)
    thresh = cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def build_model(base_cls, preprocess_fn, input_size, num_classes, freeze=True):
    inputs = layers.Input(shape=(input_size[0], input_size[1], 3))
    x = layers.Lambda(lambda img: img * 255.0)(inputs)
    x = layers.Lambda(preprocess_fn)(x)
    base_model = base_cls(include_top=False, weights="imagenet", input_tensor=x)
    if freeze:
        base_model.trainable = False
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    return model

def train_resnet50(class_names):
    train_gen, val_gen, test_gen = get_generators()

    num_classes = len(class_names)
    model = build_model(ResNet50, resnet_prep, (224, 224), num_classes, freeze=True)
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE_HEAD),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    ckpt_path = MODEL_DIR / "best_resnet50.h5"
    cb_list = [
        callbacks.ModelCheckpoint(str(ckpt_path), save_best_only=True, monitor="val_loss"),
        callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
    ]
    history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=cb_list)
    plot_history(history, MODEL_DIR / "resnet50_history.png")

    # Fine-tune
    model = tf.keras.models.load_model(ckpt_path)
    model.trainable = True
    model.compile(optimizer=optimizers.Adam(LEARNING_RATE_FINE),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_gen, validation_data=val_gen, epochs=FINE_TUNE_EPOCHS)
    model.save(MODEL_DIR / "resnet50_finetuned.h5")

    # Evaluate
    preds = model.predict(test_gen)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    with open(MODEL_DIR / "resnet50_report.txt", "w") as f:
        f.write(classification_report(y_true, y_pred, target_names=class_names))
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, MODEL_DIR / "resnet50_cm.png")

    return {"model": "resnet50", "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

def main():
    if CLASS_INDICES_PATH.exists():
        with open(CLASS_INDICES_PATH, "r") as f:
            class_names = json.load(f)
    else:
        class_names = []

    results = [train_resnet50(class_names)]
    pd.DataFrame(results).to_csv(MODEL_DIR / "transfer_learning_comparison.csv", index=False)

if __name__ == "__main__":
    main()
