"""
==================================================
ECG Sample Image Generator
==================================================
Generates realistic clinical ECG strip images on standard
millimeter grid paper for testing the ECG processing and ML pipeline.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def generate_synthetic_lead2(
    duration_sec: float = 10.0,
    sampling_rate: int = 250,
    heart_rate_bpm: float = 72.0,
    condition: str = "NORM",
    noise_level: float = 0.015
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesize a clean lead II ECG waveform with realistic P-Q-R-S-T complexes.
    Default duration is standard clinical 10.0 seconds matching PTB-XL sampling.
    """
    total_samples = int(duration_sec * sampling_rate)
    t = np.linspace(0, duration_sec, total_samples)
    signal = np.zeros(total_samples)

    rr_interval_sec = 60.0 / heart_rate_bpm
    qrs_times = np.arange(0.35, duration_sec - 0.25, rr_interval_sec)

    for qrs_t in qrs_times:
        # P-wave: 160ms before R-peak
        p_t = qrs_t - 0.16
        p_amp = 0.20 if condition != "HYP" else 0.35
        signal += p_amp * np.exp(-((t - p_t) ** 2) / (2 * (0.025 ** 2)))

        # Q-wave: 40ms before R-peak
        q_t = qrs_t - 0.04
        signal += -0.15 * np.exp(-((t - q_t) ** 2) / (2 * (0.012 ** 2)))

        # R-peak: at qrs_t
        r_amp = 1.35 if condition != "HYP" else 2.30
        signal += r_amp * np.exp(-((t - qrs_t) ** 2) / (2 * (0.014 ** 2)))

        # S-wave: 40ms after R-peak
        s_t = qrs_t + 0.04
        s_amp = -0.30 if condition != "MI" else -0.55
        signal += s_amp * np.exp(-((t - s_t) ** 2) / (2 * (0.016 ** 2)))

        # ST segment & T-wave: ~260ms after R-peak
        t_t = qrs_t + 0.26
        if condition == "MI":
            # Pronounced ST elevation and hyperacute T-wave
            st_t = qrs_t + 0.12
            signal += 0.35 * np.exp(-((t - st_t) ** 2) / (2 * (0.045 ** 2)))
            signal += 0.55 * np.exp(-((t - t_t) ** 2) / (2 * (0.06 ** 2)))
        elif condition == "STTC":
            # Significant T-wave inversion (negative deflection)
            signal += -0.35 * np.exp(-((t - t_t) ** 2) / (2 * (0.055 ** 2)))
        else:
            # Normal upright T-wave
            signal += 0.35 * np.exp(-((t - t_t) ** 2) / (2 * (0.055 ** 2)))

    # Add subtle baseline drift + minimal noise
    drift = 0.03 * np.sin(2 * np.pi * 0.25 * t)
    noise = noise_level * np.random.randn(total_samples)
    final_signal = signal + drift + noise

    return t, final_signal


def save_ecg_strip_image(
    t: np.ndarray,
    signal: np.ndarray,
    output_path: str,
    title: str = "ECG Lead II (25 mm/s, 10 mm/mV)"
):
    """
    Renders an authentic ECG paper strip with standard 1mm and 5mm grid boxes.
    Standard ECG paper:
      - 25 mm/sec: 1 large box (5mm) = 0.20 sec; 1 small box (1mm) = 0.04 sec
      - 10 mm/mV:  1 large box (5mm) = 0.5 mV;   1 small box (1mm) = 0.1 mV
    Renders cleanly without axis labels or titles to prevent text from
    interfering with CV digitization.
    """
    fig, ax = plt.subplots(figsize=(12, 3.5), dpi=150)

    # Grid limits
    t_min, t_max = t[0], t[-1]
    y_min, y_max = -0.8, 2.6

    # Background color (standard ECG paper tint)
    ax.set_facecolor("#FFF6F4")
    fig.patch.set_facecolor("#FFF6F4")

    # Major grid (0.2s x 0.5mV) - pinkish red
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.grid(which="major", color="#F4A6A6", linestyle="-", linewidth=0.8, alpha=0.85)

    # Minor grid (0.04s x 0.1mV) - lighter pink
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.04))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    ax.grid(which="minor", color="#FAD2D2", linestyle="-", linewidth=0.4, alpha=0.75)

    # Plot ECG waveform in sharp clinical black
    ax.plot(t, signal, color="#101018", linewidth=1.4, zorder=5)

    ax.set_xlim(t_min, t_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {output_path}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(base_dir, "sample_ecg")

    samples = [
        ("sample_normal_ecg.png", 72.0, "NORM", "Normal Sinus Rhythm (HR ~72 BPM)"),
        ("sample_mi_ecg.png", 84.0, "MI", "Myocardial Infarction - ST Elevation (HR ~84 BPM)"),
        ("sample_sttc_ecg.png", 68.0, "STTC", "ST/T-Wave Changes - T Inversion (HR ~68 BPM)"),
        ("sample_hypertrophy_ecg.png", 76.0, "HYP", "Left Ventricular Hypertrophy - High R Voltage (HR ~76 BPM)"),
        ("sample_bradycardia_ecg.png", 48.0, "NORM", "Sinus Bradycardia (HR ~48 BPM)"),
        ("sample_tachycardia_ecg.png", 115.0, "NORM", "Sinus Tachycardia (HR ~115 BPM)"),
    ]

    for fname, hr, cond, label in samples:
        t, sig = generate_synthetic_lead2(duration_sec=10.0, sampling_rate=250, heart_rate_bpm=hr, condition=cond)
        out_file = os.path.join(sample_dir, fname)
        save_ecg_strip_image(t, sig, out_file, title=f"Lead II — {label}")

    print("\n[SUCCESS] Generated all 6 sample ECG strips!")


if __name__ == "__main__":
    main()
