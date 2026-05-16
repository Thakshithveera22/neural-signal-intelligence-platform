"""Feature engineering for EEG epochs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import skew, kurtosis, entropy


def hjorth_params(x: np.ndarray) -> tuple[float, float, float]:
    """Compute Hjorth activity, mobility, and complexity for a 1D signal."""
    dx = np.diff(x)
    ddx = np.diff(dx)
    var0 = np.var(x) + 1e-12
    var1 = np.var(dx) + 1e-12
    var2 = np.var(ddx) + 1e-12
    activity = var0
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / mobility
    return float(activity), float(mobility), float(complexity)


def line_length(x: np.ndarray) -> float:
    """Compute line length, a common seizure-sensitive temporal feature."""
    return float(np.sum(np.abs(np.diff(x))))


def bandpower_from_psd(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    """Integrate PSD over a frequency band."""
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def spectral_entropy(psd: np.ndarray) -> float:
    """Compute normalized spectral entropy."""
    p = psd / (np.sum(psd) + 1e-12)
    return float(entropy(p) / np.log(len(p)))


def extract_epoch_features(epoch: np.ndarray, sfreq: float, bands: dict[str, tuple[float, float]],
                           channel_names: list[str] | None = None) -> dict:
    """Extract multichannel temporal and frequency features from one epoch."""
    features: dict[str, float] = {}
    n_channels = epoch.shape[0]
    channel_names = channel_names or [f"ch{i:02d}" for i in range(n_channels)]
    band_values: dict[str, list[float]] = {name: [] for name in bands}

    for ch_idx, ch_name in enumerate(channel_names[:n_channels]):
        x = epoch[ch_idx]
        freqs, psd = welch(x, fs=sfreq, nperseg=min(len(x), int(2 * sfreq)))
        features[f"{ch_name}_mean"] = float(np.mean(x))
        features[f"{ch_name}_std"] = float(np.std(x))
        features[f"{ch_name}_skew"] = float(skew(x))
        features[f"{ch_name}_kurtosis"] = float(kurtosis(x))
        features[f"{ch_name}_line_length"] = line_length(x)
        h_act, h_mob, h_comp = hjorth_params(x)
        features[f"{ch_name}_hjorth_activity"] = h_act
        features[f"{ch_name}_hjorth_mobility"] = h_mob
        features[f"{ch_name}_hjorth_complexity"] = h_comp
        features[f"{ch_name}_spectral_entropy"] = spectral_entropy(psd)
        total_power = bandpower_from_psd(freqs, psd, 0.5, 40.0) + 1e-12
        for band_name, (low, high) in bands.items():
            bp = bandpower_from_psd(freqs, psd, low, high)
            rel = bp / total_power
            features[f"{ch_name}_{band_name}_abs_power"] = bp
            features[f"{ch_name}_{band_name}_rel_power"] = rel
            band_values[band_name].append(rel)

    # Global brainwave biomarkers averaged across channels.
    for band_name, values in band_values.items():
        features[f"global_{band_name}_rel_power_mean"] = float(np.mean(values))
        features[f"global_{band_name}_rel_power_std"] = float(np.std(values))

    theta = features.get("global_theta_rel_power_mean", 0.0)
    alpha = features.get("global_alpha_rel_power_mean", 0.0)
    beta = features.get("global_beta_rel_power_mean", 0.0)
    delta = features.get("global_delta_rel_power_mean", 0.0)
    features["theta_beta_ratio"] = float(theta / (beta + 1e-12))
    features["alpha_beta_ratio"] = float(alpha / (beta + 1e-12))
    features["slow_fast_ratio"] = float((delta + theta) / (alpha + beta + 1e-12))
    return features


def extract_features_from_epochs(epochs: np.ndarray, metadata: pd.DataFrame, bands: dict[str, list[float]],
                                 channel_names: list[str] | None = None) -> pd.DataFrame:
    """Extract features for all epochs and attach labels/metadata."""
    band_tuples = {k: tuple(v) for k, v in bands.items()}
    rows = []
    for i, epoch in enumerate(epochs):
        sfreq = float(metadata.iloc[i]["sfreq"])
        row = extract_epoch_features(epoch, sfreq, band_tuples, channel_names)
        for col in ["epoch_id", "start_seconds", "end_seconds", "label_seizure"]:
            if col in metadata.columns:
                row[col] = metadata.iloc[i][col]
        rows.append(row)
    return pd.DataFrame(rows)


class CognitiveStateEstimator:
    """Transparent proxy estimator for cognitive state biomarkers.

    These scores are heuristic and should be treated as research features, not clinical labels.
    """

    @staticmethod
    def score_row(row: pd.Series | dict) -> dict[str, float]:
        r = row if isinstance(row, dict) else row.to_dict()
        theta = float(r.get("global_theta_rel_power_mean", 0.0))
        alpha = float(r.get("global_alpha_rel_power_mean", 0.0))
        beta = float(r.get("global_beta_rel_power_mean", 0.0))
        delta = float(r.get("global_delta_rel_power_mean", 0.0))
        gamma = float(r.get("global_gamma_rel_power_mean", 0.0))
        theta_beta = theta / (beta + 1e-12)
        slow_fast = (delta + theta) / (alpha + beta + gamma + 1e-12)
        attention = np.clip(beta / (theta + alpha + 1e-12), 0, 3) / 3
        workload = np.clip(theta_beta, 0, 3) / 3
        fatigue = np.clip((theta + delta) / (alpha + beta + 1e-12), 0, 3) / 3
        stress = np.clip((beta + gamma) / (alpha + theta + 1e-12), 0, 3) / 3
        anomaly = np.clip(slow_fast, 0, 5) / 5
        return {
            "attention_proxy": float(attention),
            "memory_workload_proxy": float(workload),
            "fatigue_proxy": float(fatigue),
            "cognitive_stress_proxy": float(stress),
            "brainwave_anomaly_proxy": float(anomaly),
        }
