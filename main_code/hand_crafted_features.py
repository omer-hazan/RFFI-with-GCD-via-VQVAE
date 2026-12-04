import numpy as np
import os

# Vendored into main_code/ for this release.
from dataset_preparation import LoadDataset, awgn


# Load your dataset (assuming data is already available as NumPy arrays)
# data: (30000, 8192), label: (30000,)
# Each device has 1000 signals (i.e., label 0 has signals 0-999, label 1 has signals 1000-1999, etc.)

# Example: data.shape = (30000, 8192)
# Example: label.shape = (30000,)
def process_labels(labels):
    return labels.flatten() if labels.shape[1] == 1 else labels


def compute_rf_features(signal, sampling_rate=1e6):
    """
    Compute IQ Imbalance (Amplitude & Phase), CFO, and LO Leakage for a given IQ signal.
    Args:
        signal (np.array): Complex IQ samples of shape (8192,)
        sampling_rate (float): Sampling rate of the signal in Hz (default 1 MHz)
    Returns:
        tuple: (amplitude imbalance, phase imbalance, CFO, LO leakage)
    """
    N = len(signal)

    # Separate I and Q
    I = np.real(signal)
    Q = np.imag(signal)

    # **1. Amplitude Imbalance**
    rms_I = np.sqrt(np.mean(I ** 2))
    rms_Q = np.sqrt(np.mean(Q ** 2))
    amp_imbalance = np.abs(rms_I - rms_Q) / (rms_I + rms_Q)

    # **2. Phase Imbalance**
    phase_imbalance = np.arctan2(np.mean(Q), np.mean(I))

    # **3. Carrier Frequency Offset (CFO)**
    phase_diff = np.angle(signal[1:] * np.conj(signal[:-1]))  # Phase difference between consecutive samples
    mean_phase_diff = np.mean(phase_diff)
    CFO = mean_phase_diff / (2 * np.pi * (1 / sampling_rate))  # Convert to Hz

    # **4. LO Leakage (DC component)**
    LO_leakage = np.abs(np.mean(signal))  # Mean of the complex samples

    return amp_imbalance, phase_imbalance, CFO, LO_leakage
