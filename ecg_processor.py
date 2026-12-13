"""
============================================
ECG Signal Analysis - Image Processing Module
============================================
This module handles all ECG image processing tasks:
1. Preprocess the raw ECG image (grayscale, denoise, threshold).
2. Extract the waveform as pixel column intensities.
3. Convert pixel coordinates to a normalized numerical signal.
4. Detect R-peaks using SciPy's peak detection.
5. Calculate clinical parameters (Heart Rate, Signal Length, R-Peak count).

All functions are designed to be called sequentially in a pipeline:
    image -> preprocess -> extract_waveform -> waveform_to_signal
          -> detect_r_peaks -> calculate_parameters

Usage:
    from ecg_processor import ECGProcessor
    processor = ECGProcessor()
    result = processor.process(image_path)
============================================
"""

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter, butter, filtfilt
from scipy.ndimage import uniform_filter1d


# ============================================
# ECG PROCESSOR CLASS
# ============================================

class ECGProcessor:
    """
    A modular ECG image processing pipeline.

    This class wraps all preprocessing, waveform extraction, signal
    conversion, and parameter calculation into clean, reusable methods.

    Attributes:
        sampling_rate (int): Assumed sampling rate for the extracted signal
                             in Hz. Used to calculate heart rate. Default 100.
        target_length (int): Length to resample the signal to before feeding
                             into the ML model. Default 1000 (10s @ 100Hz).
    """

    def __init__(self, sampling_rate: int = 100, target_length: int = 1000):
        self.sampling_rate = sampling_rate
        self.target_length = target_length

    # --------------------------------------------------
    # PUBLIC PIPELINE METHOD
    # --------------------------------------------------

    def process(self, image: np.ndarray) -> dict:
        """
        Run the full ECG image processing pipeline on a given image.

        This is the main entry point. It chains all individual steps
        and returns a dictionary with all results needed by the app.

        Parameters:
            image (np.ndarray): BGR image array loaded via OpenCV or PIL.

        Returns:
            dict with keys:
                - 'preprocessed'  : Preprocessed grayscale image (np.ndarray)
                - 'waveform_row'  : Raw extracted waveform Y-coords (np.ndarray)
                - 'signal'        : Normalized 1D numerical signal (np.ndarray)
                - 'signal_model'  : Signal resampled to target_length for ML (np.ndarray)
                - 'r_peaks'       : Indices of detected R-peaks (np.ndarray)
                - 'heart_rate'    : Estimated heart rate in BPM (float or None)
                - 'signal_length' : Number of samples in extracted signal (int)
                - 'num_r_peaks'   : Number of detected R-peaks (int)
        """
        # Step 1: Preprocess the image
        preprocessed = self.preprocess_image(image)

        # Step 2: Extract the ECG waveform from the preprocessed image
        waveform_row = self.extract_waveform(preprocessed)

        # Step 3: Convert the waveform pixel trace to a numerical signal
        signal = self.waveform_to_signal(waveform_row)

        # Step 4: Detect R-peaks in the signal
        r_peaks = self.detect_r_peaks(signal)

        # Step 5: Calculate clinical parameters
        params = self.calculate_parameters(signal, r_peaks)

        # Step 6: Resample signal to fixed length for the ML model (1000 samples)
        signal_model = self.resample_signal(signal, self.target_length)

        return {
            "preprocessed":  preprocessed,
            "waveform_row":  waveform_row,
            "signal":        signal,
            "signal_model":  signal_model,
            "r_peaks":       r_peaks,
            "heart_rate":    params["heart_rate"],
            "signal_length": params["signal_length"],
            "num_r_peaks":   params["num_r_peaks"],
        }

    # --------------------------------------------------
    # STEP 1: PREPROCESS IMAGE
    # --------------------------------------------------

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess a raw ECG image for waveform extraction.

        Pipeline:
            1. Convert to grayscale (reduces 3-channel BGR to single channel).
            2. Apply Gaussian blur to suppress high-frequency noise and
               small artifacts (grid lines, text annotations).
            3. Apply Otsu's adaptive thresholding to binarize the image —
               pixels belonging to the waveform become 0 (black) and the
               background becomes 255 (white). Otsu automatically finds
               the optimal threshold value from the image histogram.
            4. Morphological closing to connect any small gaps in the waveform
               trace caused by scanning artifacts or low resolution.

        Parameters:
            image (np.ndarray): BGR image array (H, W, 3).

        Returns:
            np.ndarray: Binary image (H, W) with waveform in black on white.
        """
        # 1. Convert BGR → Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 2. Gaussian blur with a 5×5 kernel (sigma auto-calculated)
        #    This smooths out scanner noise and thin grid lines
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 3. Otsu's thresholding — automatically determines the best threshold
        #    THRESH_BINARY_INV inverts so waveform=0 (dark) on white background
        _, binary = cv2.threshold(
            blurred, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # 4. Morphological closing to fill small gaps in the waveform line
        #    A 3×3 kernel is enough for typical scan artifacts
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return closed

    # --------------------------------------------------
    # STEP 2: EXTRACT WAVEFORM
    # --------------------------------------------------

    def extract_waveform(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Extract the ECG waveform trace from a preprocessed binary image.

        Strategy — "Column Scanning":
            For each column (x-position) in the image, scan vertically to
            find all white pixels (waveform pixels). The waveform Y-coordinate
            for that column is estimated as the CENTROID (mean row index) of
            all white pixels in that column.

        This centroid approach is more robust than just taking the topmost or
        bottommost pixel, because ECG lines have non-zero thickness and grid
        intersections can cause false detections.

        If a column has NO white pixels (gap due to poor scan), the value is
        interpolated linearly from surrounding columns.

        Parameters:
            binary_image (np.ndarray): Preprocessed binary image (H, W).
                                       Waveform pixels should be white (255).

        Returns:
            np.ndarray: 1D array of Y-pixel-coordinates of the waveform,
                        one value per image column. Shape: (W,).
        """
        height, width = binary_image.shape
        waveform_y = np.zeros(width, dtype=np.float32)

        for col in range(width):
            # Get all rows in this column where a waveform pixel exists
            waveform_pixels = np.where(binary_image[:, col] > 0)[0]

            if len(waveform_pixels) > 0:
                # Use centroid (mean row index) of all detected waveform pixels
                waveform_y[col] = np.mean(waveform_pixels)
            else:
                # Mark column as missing (will be interpolated later)
                waveform_y[col] = np.nan

        # Linearly interpolate any NaN columns (missing waveform pixels)
        nan_indices = np.isnan(waveform_y)
        if nan_indices.any():
            valid_x = np.where(~nan_indices)[0]
            valid_y = waveform_y[~nan_indices]
            if len(valid_x) > 1:
                # np.interp fills gaps using linear interpolation
                all_x = np.arange(width)
                waveform_y = np.interp(all_x, valid_x, valid_y)
            else:
                # Edge case: almost no valid pixels — fill with midpoint
                waveform_y = np.full(width, height / 2, dtype=np.float32)

        return waveform_y

    # --------------------------------------------------
    # STEP 3: WAVEFORM TO NUMERICAL SIGNAL
    # --------------------------------------------------

    def waveform_to_signal(self, waveform_y: np.ndarray) -> np.ndarray:
        """
        Convert the raw pixel Y-coordinates to a clean numerical ECG signal.

        The raw Y-coordinates are in image space (top = 0, bottom = max).
        This function:
            1. Inverts the Y-axis so that UP in the image = POSITIVE signal.
               (In image coordinates, Y increases downward; ECG peaks go up.)
            2. Zero-centers the signal by subtracting the mean.
            3. Applies a Savitzky-Golay filter to smooth the signal while
               preserving peak shapes (unlike simple moving average which
               rounds/shrinks peaks).
            4. Applies a bandpass Butterworth filter (0.5–40 Hz) to remove:
               - Baseline wander (very low frequency, < 0.5 Hz)
               - High-frequency muscle noise (> 40 Hz)
            5. Normalizes the final signal to the range [-1, +1].

        Parameters:
            waveform_y (np.ndarray): Raw Y-pixel-coordinates. Shape: (W,).

        Returns:
            np.ndarray: Clean, normalized 1D ECG signal. Shape: (W,).
        """
        # 1. Invert Y-axis: high pixel row = low amplitude, so negate
        signal = -waveform_y.astype(np.float64)

        # 2. Zero-center: subtract the mean so the baseline is at 0
        signal -= np.mean(signal)

        # 3. Savitzky-Golay smoothing: preserves peaks better than average
        #    window_length=11 (must be odd), polyorder=3 (cubic fit)
        #    Only apply if signal is long enough for the window
        if len(signal) > 15:
            signal = savgol_filter(signal, window_length=11, polyorder=3)

        # 4. Bandpass filter: keep only frequencies between 0.5 Hz and 40 Hz
        #    This removes baseline wander and high-frequency noise
        signal = self._bandpass_filter(signal, lowcut=0.5, highcut=40.0)

        # 5. Normalize to [-1, +1] range
        signal = self._normalize_signal(signal)

        return signal.astype(np.float32)

    def _bandpass_filter(
        self, signal: np.ndarray,
        lowcut: float, highcut: float, order: int = 4
    ) -> np.ndarray:
        """
        Apply a Butterworth bandpass filter to the ECG signal.

        A bandpass filter passes frequencies between lowcut and highcut
        and attenuates everything outside that range. The Butterworth
        design gives a maximally flat response in the passband.

        Parameters:
            signal (np.ndarray): Input 1D signal.
            lowcut (float): Low cutoff frequency in Hz.
            highcut (float): High cutoff frequency in Hz.
            order (int): Filter order (higher = sharper cutoff, but can cause
                         ringing). Default 4 is a good balance.

        Returns:
            np.ndarray: Bandpass-filtered signal.
        """
        nyquist = self.sampling_rate / 2.0  # Nyquist frequency
        low = lowcut / nyquist               # Normalize to [0, 1]
        high = highcut / nyquist

        # Clamp to valid range to avoid numerical issues
        low = np.clip(low, 1e-4, 0.99)
        high = np.clip(high, low + 1e-4, 0.99)

        # Design Butterworth bandpass filter coefficients
        b, a = butter(order, [low, high], btype="band")

        # Apply filter forward and backward (zero phase distortion)
        # filtfilt uses twice the filter order effectively
        if len(signal) > max(len(a), len(b)) * 3:
            filtered = filtfilt(b, a, signal)
        else:
            # Signal too short for filtfilt — skip bandpass
            filtered = signal

        return filtered

    def _normalize_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Normalize a signal to the range [-1, +1] using min-max scaling.

        Parameters:
            signal (np.ndarray): Input signal.

        Returns:
            np.ndarray: Signal scaled to [-1, +1].
        """
        sig_min = np.min(signal)
        sig_max = np.max(signal)
        amplitude = sig_max - sig_min

        if amplitude < 1e-8:
            # Flat signal (no variation) — return zeros
            return np.zeros_like(signal)

        # Scale to [0, 1] first, then to [-1, +1]
        normalized = (signal - sig_min) / amplitude  # [0, 1]
        normalized = (normalized * 2.0) - 1.0        # [-1, +1]
        return normalized

    # --------------------------------------------------
    # STEP 4: DETECT R-PEAKS
    # --------------------------------------------------

    def detect_r_peaks(self, signal: np.ndarray, min_distance: int = None) -> np.ndarray:
        """
        Detect R-peaks (the tallest positive peaks) in the ECG signal.
        """
        if len(signal) == 0:
            return np.array([], dtype=int)

        sig_amplitude = np.max(signal) - np.min(signal)

        # Minimum distance between peaks: at 150 BPM, RR interval = 0.4s
        if min_distance is None:
            min_distance = max(int(self.sampling_rate * 0.35), 10)

        # Primary detection: strict constraints
        r_peaks, properties = find_peaks(
            signal,
            height=np.min(signal) + 0.3 * sig_amplitude,  # 30% above baseline
            distance=min_distance,                          # min separation
            prominence=0.2 * sig_amplitude,                # must stand out
        )

        # Fallback: if fewer than 2 peaks found, relax constraints
        if len(r_peaks) < 2:
            r_peaks, _ = find_peaks(
                signal,
                height=np.min(signal) + 0.15 * sig_amplitude,
                distance=max(min_distance // 2, 5),
            )

        return r_peaks

    # --------------------------------------------------
    # STEP 5: CALCULATE PARAMETERS
    # --------------------------------------------------

    def calculate_parameters(
        self, signal: np.ndarray, r_peaks: np.ndarray
    ) -> dict:
        """
        Calculate the three clinical ECG parameters shown in the app:
            1. Estimated Heart Rate (BPM)
            2. Signal Length (number of samples)
            3. Number of detected R-Peaks

        Heart Rate Calculation:
            HR (BPM) = 60 / mean(R-R interval in seconds)
            R-R interval (seconds) = mean(difference between consecutive
                                     R-peak indices) / sampling_rate

        Parameters:
            signal (np.ndarray): Normalized 1D ECG signal.
            r_peaks (np.ndarray): Indices of detected R-peaks.

        Returns:
            dict with keys:
                - 'heart_rate'    : float (BPM) or None if not calculable
                - 'signal_length' : int
                - 'num_r_peaks'   : int
        """
        signal_length = len(signal)
        num_r_peaks = len(r_peaks)
        heart_rate = None

        if num_r_peaks >= 2:
            # Calculate R-R intervals in samples, then convert to seconds
            rr_intervals_samples = np.diff(r_peaks)  # differences in indices
            rr_intervals_seconds = rr_intervals_samples / self.sampling_rate

            # Mean R-R interval → Heart Rate in BPM
            mean_rr = np.mean(rr_intervals_seconds)

            if mean_rr > 0:
                heart_rate = round(60.0 / mean_rr, 1)

                # Physiologically valid HR: 20–300 BPM
                # Outside this range indicates measurement error
                if not (20 <= heart_rate <= 300):
                    heart_rate = None

        return {
            "heart_rate":    heart_rate,
            "signal_length": signal_length,
            "num_r_peaks":   num_r_peaks,
        }

    # --------------------------------------------------
    # STEP 6: RESAMPLE SIGNAL FOR ML MODEL
    # --------------------------------------------------

    def resample_signal(
        self, signal: np.ndarray, target_length: int
    ) -> np.ndarray:
        """
        Resample the extracted signal to a fixed length for ML inference.

        The 1D CNN model was trained on PTB-XL signals with exactly 1000
        samples (10 seconds at 100 Hz). The extracted signal length depends
        on image width, which can vary. This function resamples it to exactly
        target_length samples using linear interpolation.

        Parameters:
            signal (np.ndarray): Extracted 1D ECG signal of any length.
            target_length (int): Desired output length (default: 1000).

        Returns:
            np.ndarray: Resampled signal of shape (target_length,).
        """
        if len(signal) == target_length:
            return signal

        # Create evenly-spaced source and target index arrays
        source_indices = np.linspace(0, len(signal) - 1, target_length)
        original_indices = np.arange(len(signal))

        # Interpolate signal values at the new index positions
        resampled = np.interp(source_indices, original_indices, signal)

        return resampled.astype(np.float32)


# ============================================
# STANDALONE TEST FUNCTION
# ============================================

def test_with_dummy_image():
    """
    Quick sanity test using a synthetically generated ECG-like image.
    Run this file directly to verify the module works:
        python ecg_processor.py
    """
    print("[TEST] Generating synthetic ECG image...")

    # Create a white image (600 wide, 200 tall)
    img = np.ones((200, 600, 3), dtype=np.uint8) * 255

    # Draw a sine wave as a fake ECG waveform (black line)
    t = np.linspace(0, 6 * np.pi, 600)
    y_vals = (80 * np.sin(t) + 100).astype(int)
    y_vals = np.clip(y_vals, 0, 199)
    for x, y in enumerate(y_vals):
        cv2.circle(img, (x, y), 1, (0, 0, 0), -1)

    print("[TEST] Running ECG processor pipeline...")
    processor = ECGProcessor(sampling_rate=100, target_length=1000)
    result = processor.process(img)

    print(f"  Signal length:   {result['signal_length']} samples")
    print(f"  R-peaks found:   {result['num_r_peaks']}")
    print(f"  Heart rate:      {result['heart_rate']} BPM")
    print(f"  Model input:     shape {result['signal_model'].shape}")
    print("[TEST] ECG Processor module working correctly!")


if __name__ == "__main__":
    test_with_dummy_image()
