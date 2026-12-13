"""
============================================
ECG Signal Analysis - Model Training Script
============================================
This script:
1. Loads the PTB-XL dataset (12-lead ECG signals at 100Hz).
2. Preprocesses signals and labels into 5 diagnostic superclasses.
3. Builds a 1D CNN model using TensorFlow/Keras.
4. Trains, evaluates, and saves the model + label encoder.

Usage:
    python train_model.py

Output:
    models/ecg_model.h5         - Trained Keras model
    models/label_encoder.pkl    - Fitted LabelEncoder for class mapping
============================================
"""

import os
import ast
import numpy as np
import pandas as pd
import wfdb
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ============================================
# CONFIGURATION
# ============================================

# Path to the PTB-XL dataset root directory
DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
)

# Sampling rate: 100Hz (use records100) or 500Hz (use records500)
SAMPLING_RATE = 100

# Output directory for saved model artifacts
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Training hyperparameters
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
# Max records per diagnostic superclass (set to None for all records)
# 2000 per class = 10,000 total records for a much better-trained model
MAX_SAMPLES_PER_CLASS = 2000

# The 5 diagnostic superclasses in PTB-XL
DIAGNOSTIC_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


# ============================================
# STEP 1: AGGREGATE DIAGNOSTIC LABELS & FILTER
# ============================================

def load_and_prepare_metadata(dataset_path, max_samples_per_class=MAX_SAMPLES_PER_CLASS):
    """
    Load PTB-XL database metadata, aggregate SCP codes to 5 superclasses,
    filter to clean single-label records, and balance classes.
    """
    print("[INFO] Loading PTB-XL metadata and aggregating labels...")
    csv_path = os.path.join(dataset_path, "ptbxl_database.csv")
    df = pd.read_csv(csv_path, index_col="ecg_id")
    df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))

    scp_path = os.path.join(dataset_path, "scp_statements.csv")
    scp_df = pd.read_csv(scp_path, index_col=0)
    scp_df = scp_df[scp_df.diagnostic == 1.0]

    def aggregate_diagnostic(scp_dict):
        superclasses = []
        for code in scp_dict.keys():
            if code in scp_df.index:
                superclasses.append(scp_df.loc[code].diagnostic_class)
        return list(set(superclasses))

    df["diagnostic_superclass"] = df.scp_codes.apply(aggregate_diagnostic)

    # Filter to single-label records with exactly 1 superclass
    single_label_mask = df.diagnostic_superclass.apply(len) == 1
    df = df[single_label_mask].copy()
    df["label"] = df.diagnostic_superclass.apply(lambda x: x[0])
    df = df[df["label"].isin(DIAGNOSTIC_CLASSES)].copy()

    # Balance/sample per class if configured
    if max_samples_per_class is not None:
        sampled_dfs = []
        for cls in DIAGNOSTIC_CLASSES:
            sub_df = df[df["label"] == cls]
            n_select = min(len(sub_df), max_samples_per_class)
            sampled_dfs.append(sub_df.sample(n=n_select, random_state=42))
        df = pd.concat(sampled_dfs).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"[INFO] Selected {len(df)} records for training across {len(DIAGNOSTIC_CLASSES)} classes:")
    for cls in DIAGNOSTIC_CLASSES:
        cnt = (df["label"] == cls).sum()
        print(f"  {cls}: {cnt}")

    return df


# ============================================
# STEP 2: LOAD RAW ECG SIGNALS (FILTERED)
# ============================================

def load_raw_data(dataframe, sampling_rate, dataset_path):
    """
    Load raw ECG signal data from WFDB files for the filtered dataframe only.
    """
    print(f"[INFO] Loading raw ECG signals for {len(dataframe)} records at {sampling_rate}Hz...")
    filenames = dataframe.filename_lr if sampling_rate == 100 else dataframe.filename_hr

    signals = []
    total = len(filenames)
    for i, fname in enumerate(filenames):
        full_path = os.path.join(dataset_path, fname)
        signal, _ = wfdb.rdsamp(full_path)
        signals.append(signal)

        if (i + 1) % 1000 == 0 or (i + 1) == total:
            print(f"  Loaded {i + 1}/{total} records ({100 * (i + 1) / total:.1f}%)")

    return np.array(signals)


# ============================================
# STEP 3: PREPARE TRAINING DATA
# ============================================

def prepare_data(signals, labels_df):
    """
    Filter records to single-label samples and prepare X, y arrays.
    
    Many records in PTB-XL have multiple diagnostic labels. For simplicity
    in this prototype, we keep only records with exactly ONE diagnostic
    superclass, making this a clean multi-class classification problem.
    
    Parameters:
        signals (np.ndarray): Raw ECG signals, shape (N, 1000, 12).
        labels_df (pd.DataFrame): Metadata with 'diagnostic_superclass' column.
    
    Returns:
        X (np.ndarray): Filtered and normalized signals.
        y_encoded (np.ndarray): Integer-encoded labels.
        label_encoder (LabelEncoder): Fitted encoder for class mapping.
    """
    print("[INFO] Preparing training data...")
    
    # Since labels_df is already filtered, signals and labels align 1:1
    y_raw = labels_df["label"].values if "label" in labels_df.columns else labels_df.diagnostic_superclass.apply(lambda x: x[0]).values
    X = signals

    print(f"  Total records in target classes: {len(y_raw)}")
    print(f"  Class distribution:")
    for cls in DIAGNOSTIC_CLASSES:
        count = (y_raw == cls).sum()
        print(f"    {cls}: {count} ({100 * count / len(y_raw):.1f}%)")
    
    # Encode string labels to integers: NORM=0, MI=1, STTC=2, CD=3, HYP=4
    label_encoder = LabelEncoder()
    label_encoder.fit(DIAGNOSTIC_CLASSES)
    y_encoded = label_encoder.transform(y_raw)
    
    # Normalize each signal channel to zero mean and unit variance
    print("[INFO] Normalizing signals...")
    n_samples, n_timesteps, n_leads = X.shape
    X_reshaped = X.reshape(-1, n_leads)
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X_reshaped).reshape(n_samples, n_timesteps, n_leads)
    
    print(f"  Final data shape: X={X_normalized.shape}, y={y_encoded.shape}")
    return X_normalized, y_encoded, label_encoder, scaler


# ============================================
# STEP 4: BUILD THE 1D CNN MODEL
# ============================================

def build_model(input_shape, num_classes):
    """
    Build a 1D Convolutional Neural Network for ECG classification.
    
    Architecture:
        - 3 Conv1D blocks (each: Conv1D -> BatchNorm -> ReLU -> MaxPool -> Dropout)
        - Global Average Pooling to reduce temporal dimension
        - Dense layers with dropout for classification
        - Softmax output for multi-class probabilities
    
    This architecture is well-suited for 1D time-series data like ECG signals.
    The increasing filter sizes (64 -> 128 -> 256) allow the network to learn
    increasingly complex temporal patterns.
    
    Parameters:
        input_shape (tuple): Shape of input (timesteps, leads), e.g., (1000, 12).
        num_classes (int): Number of output classes (5 for our superclasses).
    
    Returns:
        keras.Model: Compiled CNN model ready for training.
    """
    print(f"[INFO] Building 1D CNN model...")
    print(f"  Input shape: {input_shape}")
    print(f"  Output classes: {num_classes}")
    
    model = keras.Sequential([
        # ---- Convolutional Block 1 ----
        # Learns low-level features like individual wave shapes (P, QRS, T)
        layers.Conv1D(
            filters=64, kernel_size=15, padding="same",
            input_shape=input_shape, name="conv1"
        ),
        layers.BatchNormalization(name="bn1"),
        layers.Activation("relu", name="relu1"),
        layers.MaxPooling1D(pool_size=2, name="pool1"),
        layers.Dropout(0.2, name="drop1"),
        
        # ---- Convolutional Block 2 ----
        # Learns mid-level features like wave intervals and morphology
        layers.Conv1D(
            filters=128, kernel_size=11, padding="same", name="conv2"
        ),
        layers.BatchNormalization(name="bn2"),
        layers.Activation("relu", name="relu2"),
        layers.MaxPooling1D(pool_size=2, name="pool2"),
        layers.Dropout(0.2, name="drop2"),
        
        # ---- Convolutional Block 3 ----
        # Learns high-level features like rhythm patterns and abnormalities
        layers.Conv1D(
            filters=256, kernel_size=7, padding="same", name="conv3"
        ),
        layers.BatchNormalization(name="bn3"),
        layers.Activation("relu", name="relu3"),
        layers.MaxPooling1D(pool_size=2, name="pool3"),
        layers.Dropout(0.3, name="drop3"),
        
        # ---- Global Average Pooling ----
        # Reduces each feature map to a single value, making the model
        # invariant to the exact position of features in time
        layers.GlobalAveragePooling1D(name="gap"),
        
        # ---- Dense Classification Head ----
        layers.Dense(128, activation="relu", name="dense1"),
        layers.Dropout(0.4, name="drop4"),
        layers.Dense(64, activation="relu", name="dense2"),
        layers.Dropout(0.3, name="drop5"),
        
        # ---- Output Layer ----
        # Softmax gives probability distribution over the 5 classes
        layers.Dense(num_classes, activation="softmax", name="output"),
    ])
    
    # Compile with Adam optimizer and sparse categorical crossentropy
    # (sparse because labels are integers, not one-hot vectors)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    model.summary()
    return model


# ============================================
# STEP 5: TRAIN AND EVALUATE
# ============================================

def train_model(model, X_train, y_train, X_val, y_val):
    """
    Train the model with early stopping and learning rate reduction.
    
    Callbacks:
        - EarlyStopping: Stops training if validation loss doesn't improve
          for 7 epochs, restoring the best weights.
        - ReduceLROnPlateau: Halves the learning rate if validation loss
          plateaus for 3 epochs, allowing finer optimization.
    
    Parameters:
        model: Compiled Keras model.
        X_train, y_train: Training data and labels.
        X_val, y_val: Validation data and labels.
    
    Returns:
        history: Keras training history object.
    """
    print("[INFO] Starting training...")
    
    callbacks = [
        # Stop early if no improvement for 7 epochs
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate when loss plateaus
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def evaluate_model(model, X_test, y_test, label_encoder):
    """
    Evaluate the trained model and print classification metrics.
    
    Parameters:
        model: Trained Keras model.
        X_test, y_test: Test data and labels.
        label_encoder: LabelEncoder for mapping integers back to class names.
    """
    print("\n[INFO] Evaluating on test set...")
    
    # Get test loss and accuracy
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    
    # Generate predictions
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    
    # Print detailed classification report
    class_names = label_encoder.classes_
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=3))
    
    # Print confusion matrix
    print("  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Classes: {list(class_names)}")
    print(cm)


# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """
    Main training pipeline:
    1. Load PTB-XL metadata and aggregate diagnostic labels.
    2. Load raw ECG signals from WFDB files.
    3. Prepare and normalize the data.
    4. Split into train/validation/test sets.
    5. Build, train, and evaluate the 1D CNN.
    6. Save the trained model and label encoder.
    """
    # Ensure the output directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # --- Load Data ---
    labels_df = load_and_prepare_metadata(DATASET_PATH)
    signals = load_raw_data(labels_df, SAMPLING_RATE, DATASET_PATH)
    
    # --- Prepare Data ---
    X, y, label_encoder, scaler = prepare_data(signals, labels_df)
    
    # --- Split Data ---
    # First split: 80% train+val, 20% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # Second split: 80% train, 20% validation (from the 80% above)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=VALIDATION_SPLIT,
        random_state=42, stratify=y_trainval
    )
    
    print(f"\n[INFO] Data splits:")
    print(f"  Train:      {X_train.shape[0]} samples")
    print(f"  Validation: {X_val.shape[0]} samples")
    print(f"  Test:       {X_test.shape[0]} samples")
    
    # --- Build Model ---
    input_shape = (X_train.shape[1], X_train.shape[2])  # (1000, 12)
    num_classes = len(DIAGNOSTIC_CLASSES)
    model = build_model(input_shape, num_classes)
    
    # --- Train ---
    history = train_model(model, X_train, y_train, X_val, y_val)
    
    # --- Evaluate ---
    evaluate_model(model, X_test, y_test, label_encoder)
    
    # --- Save Artifacts ---
    model_path = os.path.join(MODEL_DIR, "ecg_model.h5")
    encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    
    model.save(model_path)
    joblib.dump(label_encoder, encoder_path)
    joblib.dump(scaler, scaler_path)
    
    print(f"\n[SUCCESS] Model saved to:         {model_path}")
    print(f"[SUCCESS] Label encoder saved to: {encoder_path}")
    print(f"[SUCCESS] Scaler saved to:         {scaler_path}")
    print("\nStep 2 complete! You can now proceed to Step 3.")


if __name__ == "__main__":
    main()
