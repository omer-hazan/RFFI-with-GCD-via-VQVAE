import numpy as np

def estimate_snr_spectral(signals, fs=25e6, bw=20e6):
    N, L, _ = signals.shape
    complex_sigs = signals[..., 0] + 1j * signals[..., 1]
    window = np.hanning(L)
    complex_sigs_windowed = complex_sigs * window
    
    spectra = np.fft.fftshift(np.fft.fft(complex_sigs_windowed, axis=1), axes=1)
    psd = np.abs(spectra)**2
    
    freqs = np.linspace(-fs/2, fs/2, L)
    sig_mask = np.abs(freqs) <= (bw / 2.0 * 0.9)
    noise_mask = np.abs(freqs) > (bw / 2.0 * 1.1)
    
    mean_noise_power_per_bin = np.mean(psd[:, noise_mask], axis=1)
    mean_total_power_per_sig_bin = np.mean(psd[:, sig_mask], axis=1)
    
    mean_sig_power_per_bin = np.maximum(mean_total_power_per_sig_bin - mean_noise_power_per_bin, 1e-10)
    linear_snr = mean_sig_power_per_bin / np.maximum(mean_noise_power_per_bin, 1e-12)
    snr_db = 10 * np.log10(linear_snr)
    
    stats = {
        'mean': np.mean(snr_db),
        'median': np.median(snr_db),
        'std': np.std(snr_db),
        'min': np.min(snr_db),
        'max': np.max(snr_db)
    }
    
    return snr_db, stats

def add_awgn_to_target_snr(signals, target_snr_db, estimated_snr_db=None, fs=25e6, bw=20e6, seed=None):
    N, L, _ = signals.shape
    if estimated_snr_db is None:
        estimated_snr_db, _ = estimate_snr_spectral(signals, fs=fs, bw=bw)
    if seed is not None:
        np.random.seed(seed)
        
    snr_orig_linear = 10 ** (estimated_snr_db / 10.0)
    snr_tgt_linear = 10 ** (target_snr_db / 10.0)
    noisy_signals = np.copy(signals)
    
    for i in range(N):
        if target_snr_db >= estimated_snr_db[i]:
            continue
            
        complex_sig = signals[i, :, 0] + 1j * signals[i, :, 1]
        p_total = np.mean(np.abs(complex_sig)**2)
        
        p_noise_orig = p_total / (snr_orig_linear[i] + 1)
        p_sig = p_noise_orig * snr_orig_linear[i]
        
        p_noise_add_total = (p_sig / snr_tgt_linear) - p_noise_orig
        p_noise_add_total = max(0.0, float(p_noise_add_total))
        
        std_dev_add = np.sqrt(p_noise_add_total / 2.0)
        
        noise_i = np.random.normal(0, std_dev_add, L)
        noise_q = np.random.normal(0, std_dev_add, L)
        
        noisy_signals[i, :, 0] += noise_i
        noisy_signals[i, :, 1] += noise_q
        
    return noisy_signals

def add_awgn_eval(signals, target_snr_db, repeat_index=0, label="", fs=25e6, bw=20e6):
    """
    Apply AWGN to EVALUATION signals for the robustness sweep.

    Thin wrapper over add_awgn_to_target_snr -- the noise maths lives there and is not
    duplicated. What this adds is a deterministic-but-distinct seed per (target SNR,
    repeat), which the sweep depends on:

    The VQ-VAE pipelines are fully deterministic (verify_backfill.py: 34/34 and 34/34
    exact reproduction on identical configs). Running a repeat with the same noise draw
    would therefore return an identical result and a standard deviation of exactly zero,
    which would read as "this arm is perfectly stable" when in truth it was never
    re-randomised. Varying the seed per repeat makes each repeat a different channel
    realisation at the same SNR, so the spread measures sensitivity to the realisation.

    Defaults fs=25e6 / bw=20e6 are the WiFi (WiSig) capture parameters that
    estimate_snr_spectral was written for. This helper is WiSig-only; LoRa is excluded
    from the sweep because its bandwidth is not recorded anywhere in the repo and a wrong
    value would silently mislabel every target SNR.

    signals : (N, L, 2) float array
    returns : noised copy, same shape
    """
    if target_snr_db is None:
        return signals

    # stable across processes (Python's hash() is salted per interpreter)
    seed = (int(round(float(target_snr_db) * 10)) * 1000 + int(repeat_index) * 7919) % (2 ** 31 - 1)

    est, _ = estimate_snr_spectral(signals, fs=fs, bw=bw)
    report_snr_stats(est, label=f"{label} native" if label else "native")

    out = add_awgn_to_target_snr(
        signals, target_snr_db=float(target_snr_db),
        estimated_snr_db=est, fs=fs, bw=bw, seed=seed,
    )
    n_touched = int(np.sum(est > float(target_snr_db)))
    print(f"[AWGN] {label or 'signals'}: target={target_snr_db} dB  repeat={repeat_index}  "
          f"seed={seed}  noised {n_touched}/{len(est)} samples "
          f"({len(est) - n_touched} already below target, left unchanged)")
    return out


def report_snr_stats(snr_db_array, label="Dataset"):
    stats = {
        'mean': np.mean(snr_db_array),
        'median': np.median(snr_db_array),
        'std': np.std(snr_db_array),
        'min': np.min(snr_db_array),
        'max': np.max(snr_db_array)
    }
    
    print(f"[{label} SNR Stats] Mean: {stats['mean']:.2f} dB, Median: {stats['median']:.2f} dB, "
          f"Min: {stats['min']:.2f} dB, Max: {stats['max']:.2f} dB")
    return stats
