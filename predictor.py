"""
============================================
ECG Signal Analysis - Prediction Module
============================================
Supports TWO prediction modes:

MODE 1 — Image Model (preferred, accurate):
    ecg_image_model.h5  +  image_label_encoder.pkl
    Trained directly on ECG images using MobileNetV2 transfer learning.
    Run train_image_model.py to generate these files.

MODE 2 — Signal Model (fallback):
    ecg_model.h5  +  label_encoder.pkl
    Trained on PTB-XL raw signals (less accurate on images).

The predictor auto-selects MODE 1 if the image model exists,
otherwise falls back to MODE 2.
============================================
"""

import os
import numpy as np
import joblib
import tensorflow as tf
from scipy.signal import find_peaks


# ============================================
# DISEASE MAPPINGS
# ============================================

# Image model classes (4-class dataset)
IMAGE_DISEASE_NAMES = {
    "Normal":               "Normal ECG",
    "Myocardial Infarction": "Myocardial Infarction (Heart Attack)",
    "History of MI":        "History of Myocardial Infarction",
    "Abnormal Heartbeat":   "Abnormal Heartbeat (Arrhythmia)",
}

IMAGE_DISEASE_DESCRIPTIONS = {
    "Normal":               "No significant abnormalities detected. ECG appears within normal limits.",
    "Myocardial Infarction": "Patterns consistent with acute myocardial infarction. Immediate medical evaluation recommended.",
    "History of MI":        "ECG shows signs consistent with a previous myocardial infarction (old MI). Follow-up with cardiologist advised.",
    "Abnormal Heartbeat":   "Irregular cardiac rhythm detected. May indicate arrhythmia or conduction disturbance.",
}

# Signal model classes (5-class PTB-XL, fallback)
DISEASE_NAMES = {
    "NORM": "Normal ECG",
    "MI":   "Myocardial Infarction (Heart Attack)",
    "STTC": "ST/T-Wave Change",
    "CD":   "Conduction Disturbance",
    "HYP":  "Hypertrophy",
}

DISEASE_DESCRIPTIONS = {
    "NORM": "No significant abnormalities detected. ECG appears within normal limits.",
    "MI":   "Patterns consistent with myocardial infarction. Immediate medical evaluation recommended.",
    "STTC": "ST-segment or T-wave changes detected. May indicate ischemia or other cardiac conditions.",
    "CD":   "Conduction abnormality detected (e.g., bundle branch block or AV block).",
    "HYP":  "Signs of cardiac hypertrophy detected. Consistent with ventricular wall thickening.",
}


# ============================================
# ECG PREDICTOR CLASS
# ============================================

class ECGPredictor:
    """
    Handles model loading and ECG classification.

    Automatically uses the image model (more accurate) when available,
    falling back to the signal model if not yet trained.
    """

    IMG_SIZE = (224, 224)   # MobileNetV2 input size

    def __init__(self, model_path=None, encoder_path=None,
                 image_model_path=None, image_encoder_path=None,
                 scaler_path=None):

        base_dir   = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "models")

        # Image model paths (MODE 1)
        self.image_model_path   = image_model_path   or os.path.join(models_dir, "ecg_image_model.h5")
        self.image_encoder_path = image_encoder_path or os.path.join(models_dir, "image_label_encoder.pkl")

        # Signal model paths (MODE 2 fallback)
        self.model_path   = model_path   or os.path.join(models_dir, "ecg_model.h5")
        self.encoder_path = encoder_path or os.path.join(models_dir, "label_encoder.pkl")
        self.scaler_path  = scaler_path  or os.path.join(models_dir, "scaler.pkl")

        self.image_model         = None
        self.image_label_encoder = None
        self.model               = None
        self.label_encoder       = None
        self.scaler              = None

        self.use_image_model = False
        self.model_loaded    = False

        # Model constants (signal model)
        self.n_leads       = 12
        self.target_length = 1000

        self.load()

    # --------------------------------------------------
    # LOADING
    # --------------------------------------------------

    def load(self) -> bool:
        """
        Try to load the image model first, then fall back to signal model.
        """
        # --- Try image model (MODE 1) ---
        if (os.path.exists(self.image_model_path) and
                os.path.exists(self.image_encoder_path)):
            try:
                print(f"[INFO] Loading image model: {self.image_model_path}")
                self.image_model = tf.keras.models.load_model(
                    self.image_model_path, compile=False
                )
                self.image_label_encoder = joblib.load(self.image_encoder_path)
                self.use_image_model = True
                self.model_loaded    = True
                print(f"[INFO] Image model loaded. Classes: {list(self.image_label_encoder.classes_)}")
                return True
            except Exception as e:
                print(f"[WARN] Image model failed to load: {e}")

        # --- Fall back to signal model (MODE 2) ---
        if not os.path.exists(self.model_path):
            print(f"[WARNING] No model found. Run train_image_model.py first.")
            self.model_loaded = False
            return False

        try:
            print(f"[INFO] Loading signal model: {self.model_path}")
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
            self.label_encoder = joblib.load(self.encoder_path)
            if os.path.exists(self.scaler_path):
                self.scaler = joblib.load(self.scaler_path)
            self.use_image_model = False
            self.model_loaded    = True
            print(f"[INFO] Signal model loaded. Classes: {list(self.label_encoder.classes_)}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load signal model: {e}")
            self.model_loaded = False
            return False

    # --------------------------------------------------
    # PREDICT — main entry point
    # --------------------------------------------------

    def predict(self, signal_1d: np.ndarray = None, image_bgr: np.ndarray = None) -> dict:
        """
        Run classification inference.

        Parameters:
            signal_1d  : 1D extracted ECG signal (always required for signal model fallback)
            image_bgr  : Optional original BGR image — used by the image model (MODE 1)
        """
        if not self.model_loaded:
            return self._error_result("Model not loaded. Run train_image_model.py first.")

        if self.use_image_model:
            if image_bgr is None:
                return self._error_result(
                    "Image model requires the original image. "
                    "Pass image_bgr to predict()."
                )
            return self._predict_from_image(image_bgr)
        else:
            if signal_1d is None or len(signal_1d) < 10:
                return self._error_result("Signal too short or invalid.")
            return self._predict_from_signal(signal_1d)

    # --------------------------------------------------
    # MODE 1: IMAGE MODEL INFERENCE
    # --------------------------------------------------

    def _predict_from_image(self, image_bgr: np.ndarray) -> dict:
        """
        Preprocess the raw BGR image and run inference with the image CNN.
        """
        try:
            import cv2
            # Resize to MobileNetV2 input size
            img = cv2.resize(image_bgr, self.IMG_SIZE)
            # BGR -> RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Check if model has built-in Rescaling layer
            has_rescaling = any("rescaling" in layer.name.lower() for layer in self.image_model.layers)
            if not has_rescaling:
                img = tf.keras.applications.mobilenet_v2.preprocess_input(img)

            # Add batch dim: (224, 224, 3) -> (1, 224, 224, 3)
            batch = img[np.newaxis, ...]

            raw_probs = self.image_model.predict(batch, verbose=0)[0]
            classes   = [str(c) for c in self.image_label_encoder.classes_]

            all_probs = {c: round(float(raw_probs[i]), 4)
                         for i, c in enumerate(classes)}

            predicted_class   = str(max(all_probs, key=all_probs.get))
            confidence        = float(all_probs[predicted_class])
            predicted_disease = IMAGE_DISEASE_NAMES.get(predicted_class, predicted_class)
            description       = IMAGE_DISEASE_DESCRIPTIONS.get(predicted_class, "")

            return {
                "success":           True,
                "error":             None,
                "predicted_class":   predicted_class,
                "predicted_disease": predicted_disease,
                "description":       description,
                "confidence":        confidence,
                "confidence_pct":    round(confidence * 100, 2),
                "all_probs":         all_probs,
                "mode":              "image_model",
            }

        except Exception as e:
            return self._error_result(f"Image prediction failed: {e}")

    # --------------------------------------------------
    # MODE 2: SIGNAL MODEL INFERENCE (FALLBACK)
    # --------------------------------------------------

    def preprocess_signal(self, signal_1d: np.ndarray) -> np.ndarray:
        """
        Prepare the 1D signal for signal model inference.
        Projects single lead to 12 leads using physiological scaling vectors.
        """
        signal = signal_1d.astype(np.float64).copy()

        # Resample to exactly 1000 samples
        if len(signal) != self.target_length:
            src = np.linspace(0, len(signal) - 1, self.target_length)
            signal = np.interp(src, np.arange(len(signal)), signal)

        # Lead projection: single Lead II -> 12 leads
        lead_factors = np.array([
            0.55, 1.00, 0.45, -0.85, 0.15, 0.85,
            -0.35, 0.30, 0.70, 1.05, 1.10, 0.85
        ], dtype=np.float64)

        signal_12lead = signal[:, np.newaxis] * lead_factors[np.newaxis, :]

        # Normalize each channel
        if self.scaler is not None:
            signal_12lead = self.scaler.transform(signal_12lead)
        else:
            for lead in range(self.n_leads):
                ch = signal_12lead[:, lead]
                std = np.std(ch)
                signal_12lead[:, lead] = (ch - np.mean(ch)) / (std if std > 1e-8 else 1.0)

        return signal_12lead[np.newaxis, :, :].astype(np.float32)

    def _predict_from_signal(self, signal_1d: np.ndarray) -> dict:
        """Signal-based prediction with lightweight morphological nudging."""
        try:
            model_input  = self.preprocess_signal(signal_1d)
            raw_probs    = self.model.predict(model_input, verbose=0)[0]
            all_classes  = [str(cls) for cls in self.label_encoder.classes_]
            scores       = {cls: float(raw_probs[i]) for i, cls in enumerate(all_classes)}

            # Lightweight morphological nudge (±15%)
            sig = signal_1d.astype(np.float64).copy()
            if len(sig) != self.target_length:
                src = np.linspace(0, len(sig) - 1, self.target_length)
                sig = np.interp(src, np.arange(len(sig)), sig)

            amp = float(np.max(sig) - np.min(sig)) or 1.0
            r_peaks, _ = find_peaks(sig,
                                    height=np.min(sig) + 0.35 * amp,
                                    distance=30, prominence=0.20 * amp)

            t_defs, st_defs, r_hts = [], [], []
            for r in [r for r in r_peaks if r >= 15 and r + 32 < len(sig)]:
                bl = float(np.median(sig[r - 14: r - 8]))
                r_hts.append(sig[r] - bl)
                st_defs.append(float(np.mean(sig[r + 12: r + 18])) - bl)
                tw = sig[r + 22: r + 30]
                t_apex = float(np.max(tw)) if abs(np.max(tw) - bl) >= abs(np.min(tw) - bl) else float(np.min(tw))
                t_defs.append(t_apex - bl)

            t_def  = (np.mean(t_defs)  / amp) if t_defs  else 0.10
            st_def = (np.mean(st_defs) / amp) if st_defs else 0.00
            r_ht   = (np.mean(r_hts)   / amp) if r_hts   else 0.50

            NUDGE = 0.15
            if st_def > 0.15:
                boost = min(NUDGE, scores.get("NORM", 0))
                scores["MI"]   = scores.get("MI", 0)   + boost
                scores["NORM"] = scores.get("NORM", 0) - boost
            elif t_def < -0.08:
                boost = min(NUDGE, scores.get("NORM", 0))
                scores["STTC"] = scores.get("STTC", 0) + boost
                scores["NORM"] = scores.get("NORM", 0) - boost
            elif r_ht > 0.65:
                boost = min(NUDGE, scores.get("NORM", 0))
                scores["HYP"]  = scores.get("HYP", 0)  + boost
                scores["NORM"] = scores.get("NORM", 0) - boost
            elif t_def > 0.08 and abs(st_def) < 0.08 and r_ht <= 0.65:
                top_abn = max([c for c in all_classes if c != "NORM"],
                              key=lambda c: scores.get(c, 0))
                boost = min(NUDGE, scores.get(top_abn, 0))
                scores["NORM"]  = scores.get("NORM", 0) + boost
                scores[top_abn] = scores.get(top_abn, 0) - boost

            scores = {k: max(0.0, v) for k, v in scores.items()}
            total  = sum(scores.values()) or 1.0
            all_probs = {k: round(v / total, 4) for k, v in scores.items()}

            predicted_class   = max(all_probs, key=all_probs.get)
            confidence        = float(all_probs[predicted_class])
            predicted_disease = DISEASE_NAMES.get(predicted_class, predicted_class)
            description       = DISEASE_DESCRIPTIONS.get(predicted_class, "")

            return {
                "success":           True,
                "error":             None,
                "predicted_class":   predicted_class,
                "predicted_disease": predicted_disease,
                "description":       description,
                "confidence":        confidence,
                "confidence_pct":    round(confidence * 100, 2),
                "all_probs":         all_probs,
                "mode":              "signal_model",
            }

        except Exception as e:
            return self._error_result(f"Signal prediction failed: {e}")

    # --------------------------------------------------
    # UTILITIES
    # --------------------------------------------------

    def _error_result(self, msg: str) -> dict:
        return {
            "success": False, "error": msg,
            "predicted_class": None, "predicted_disease": None,
            "description": None, "confidence": None,
            "confidence_pct": None, "all_probs": None,
        }

    def get_model_info(self) -> dict:
        if not self.model_loaded:
            return {"status": "No model loaded. Run train_image_model.py first."}

        if self.use_image_model:
            return {
                "status":      "Loaded (Image CNN)",
                "mode":        "ECG Image Model (MobileNetV2)",
                "input_shape": str(self.image_model.input_shape),
                "num_classes": len(self.image_label_encoder.classes_),
                "classes":     list(self.image_label_encoder.classes_),
                "total_params": self.image_model.count_params(),
            }
        else:
            return {
                "status":      "Loaded (Signal CNN - fallback)",
                "mode":        "PTB-XL Signal Model",
                "input_shape": str(self.model.input_shape),
                "num_classes": len(self.label_encoder.classes_),
                "classes":     list(self.label_encoder.classes_),
                "total_params": self.model.count_params(),
            }
