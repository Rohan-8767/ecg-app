"""
==============================================================================
CardioScan AI — High-Accuracy ECG Image Classification Training
==============================================================================
Trains a MobileNetV2 CNN directly on the 4-class ECG image dataset:
  1. Myocardial Infarction
  2. History of MI
  3. Abnormal Heartbeat
  4. Normal

Uses all 3,023 training images and evaluates on 928 test images.
==============================================================================
"""

import os
import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "..", "ECG_image DATA")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Clean label mapping from folder names
FOLDER_MAP = {
    "ECG Images of Myocardial Infarction Patients (240x12=2880)": "Myocardial Infarction",
    "ECG Images of Patient that have History of MI (172x12=2064)": "History of MI",
    "ECG Images of Patient that have abnormal heartbeat (233x12=2796)": "Abnormal Heartbeat",
    "Normal Person ECG Images (284x12=3408)": "Normal",
}


def build_datasets():
    train_dir = os.path.join(DATASET_PATH, "train")
    test_dir = os.path.join(DATASET_PATH, "test")

    print("[INFO] Loading datasets from disk...")
    raw_train = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42
    )

    raw_test = tf.keras.preprocessing.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_names = raw_train.class_names
    clean_classes = [FOLDER_MAP.get(name, name) for name in class_names]
    print(f"[INFO] Discovered classes ({len(clean_classes)}):")
    for idx, (raw_name, clean_name) in enumerate(zip(class_names, clean_classes)):
        print(f"  Index {idx} -> {clean_name} (from '{raw_name[:35]}...')")

    train_ds = raw_train.prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = raw_test.prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, test_ds, clean_classes, raw_test


def build_model(num_classes):
    print("\n[INFO] Initializing MobileNetV2 architecture...")
    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="image_input")
    # MobileNetV2 normalization: [0, 255] -> [-1, 1]
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    model = keras.Model(inputs, outputs, name="ECG_MobileNetV2")
    return model, base_model


def train_pipeline():
    train_ds, test_ds, clean_classes, raw_test = build_datasets()
    model, base_model = build_model(len(clean_classes))

    # Phase 1: Train Head Only
    print("\n" + "=" * 60)
    print("PHASE 1: Training Classification Head (Backbone Frozen)")
    print("=" * 60)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks_phase1 = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1)
    ]

    model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=7,
        callbacks=callbacks_phase1,
        verbose=1
    )

    # Phase 2: Fine-Tuning Top 30 Layers
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-Tuning Top Backbone Layers")
    print("=" * 60)
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks_phase2 = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]

    model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=6,
        callbacks=callbacks_phase2,
        verbose=1
    )

    # Final Evaluation
    print("\n" + "=" * 60)
    print("FINAL TEST SET EVALUATION")
    print("=" * 60)
    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"  Test Loss:     {loss:.4f}")
    print(f"  Test Accuracy: {acc * 100:.2f}%")

    # True vs Predicted
    y_true = np.concatenate([y.numpy() for _, y in raw_test])
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=clean_classes, digits=3))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    # Save Model & Encoder
    model_path = os.path.join(MODEL_DIR, "ecg_image_model.h5")
    encoder_path = os.path.join(MODEL_DIR, "image_label_encoder.pkl")

    model.save(model_path)

    # Create label encoder preserving exact class order
    encoder = LabelEncoder()
    encoder.classes_ = np.array(clean_classes)
    joblib.dump(encoder, encoder_path)

    print(f"\n[SUCCESS] Model saved:   {model_path}")
    print(f"[SUCCESS] Encoder saved: {encoder_path}")


if __name__ == "__main__":
    train_pipeline()
