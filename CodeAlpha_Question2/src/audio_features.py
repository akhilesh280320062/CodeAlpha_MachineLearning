"""Speech signal processing and MFCC/spectral feature extraction using NumPy & SciPy."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly, stft


DEFAULT_SR = 22050
DEFAULT_DURATION = 3.0
DEFAULT_N_FFT = 1024
DEFAULT_HOP_LENGTH = 512
DEFAULT_N_MELS = 64
DEFAULT_N_MFCC = 40
# 40 MFCC + 40 Delta + 40 Delta-Delta + 4 acoustic prosody (RMS, ZCR, Centroid, Rolloff)
FEATURE_DIM = DEFAULT_N_MFCC * 3 + 4
TARGET_FRAMES = int(np.ceil((DEFAULT_SR * DEFAULT_DURATION) / DEFAULT_HOP_LENGTH)) + 1


def load_wav(
    file_path: str | Path,
    target_sr: int = DEFAULT_SR,
    duration: float = DEFAULT_DURATION,
    trim_silence: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load a WAV file, convert to mono float32, resample, trim silence, and pad/crop."""
    sr, data = wavfile.read(str(file_path))

    # Convert PCM integer or unsigned formats to float32 in [-1, 1]
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        else:
            max_val = float(np.iinfo(data.dtype).max)
            audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != target_sr and len(audio) > 0:
        divisor = gcd(int(sr), int(target_sr))
        up = int(target_sr) // divisor
        down = int(sr) // divisor
        audio = resample_poly(audio, up, down).astype(np.float32)

    if trim_silence and len(audio) > 512:
        audio = trim_leading_trailing_silence(audio, top_db=28.0)

    # Peak normalize non-silent audio
    peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
    if peak > 1e-6:
        audio = audio / peak

    target_len = int(target_sr * duration)
    if len(audio) < target_len:
        pad_total = target_len - len(audio)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        audio = np.pad(audio, (pad_left, pad_right), mode="constant")
    elif len(audio) > target_len:
        start = (len(audio) - target_len) // 2
        audio = audio[start : start + target_len]

    return audio.astype(np.float32), target_sr


def trim_leading_trailing_silence(
    audio: np.ndarray,
    top_db: float = 28.0,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """Trim leading and trailing segments below top_db from peak frame RMS."""
    if len(audio) <= frame_length:
        return audio
    n_frames = 1 + (len(audio) - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_length)[::hop_length][:n_frames]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    ref = np.max(rms)
    if ref <= 1e-8:
        return audio
    db = 20.0 * np.log10(rms / ref + 1e-12)
    active = np.where(db > -top_db)[0]
    if len(active) == 0:
        return audio
    start_sample = max(0, int(active[0]) * hop_length)
    end_sample = min(len(audio), int(active[-1]) * hop_length + frame_length)
    return audio[start_sample:end_sample]


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = DEFAULT_SR,
    n_fft: int = DEFAULT_N_FFT,
    n_mels: int = DEFAULT_N_MELS,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Construct an area-normalized triangular Mel filterbank matrix (n_mels, 1 + n_fft // 2)."""
    if fmax is None:
        fmax = sr / 2.0
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sr / 2.0, 1 + n_fft // 2)

    filterbank = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        up_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
        down_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
        filterbank[m - 1] = np.maximum(0.0, np.minimum(up_slope, down_slope))
        # Slaney-style area normalization
        enorm = 2.0 / max(f_right - f_left, 1e-8)
        filterbank[m - 1] *= enorm
    return filterbank


_MEL_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def get_mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    key = (sr, n_fft, n_mels)
    if key not in _MEL_FB_CACHE:
        _MEL_FB_CACHE[key] = build_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    return _MEL_FB_CACHE[key]


def compute_delta(features: np.ndarray, width: int = 9) -> np.ndarray:
    """Compute local linear regression delta along the time axis (axis=1)."""
    half = width // 2
    padded = np.pad(features, ((0, 0), (half, half)), mode="edge")
    weights = np.arange(-half, half + 1, dtype=np.float32)
    denom = float(np.sum(weights ** 2))
    delta = np.zeros_like(features, dtype=np.float32)
    for idx, w in enumerate(weights):
        delta += w * padded[:, idx : idx + features.shape[1]]
    return delta / max(denom, 1e-8)


def extract_speech_features(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_mels: int = DEFAULT_N_MELS,
    n_mfcc: int = DEFAULT_N_MFCC,
) -> dict[str, np.ndarray]:
    """Extract Log-Mel spectrogram, MFCCs, Delta/Delta-Delta MFCCs, and prosody features."""
    _, _, zxx = stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="zeros",
        padded=True,
    )
    mag_spec = np.abs(zxx).astype(np.float32)
    power_spec = mag_spec ** 2

    mel_fb = get_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel_spec = np.dot(mel_fb, power_spec)
    log_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))

    # MFCC via orthonormal Type-II DCT
    mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc].astype(np.float32)
    delta_mfcc = compute_delta(mfcc, width=9)
    delta2_mfcc = compute_delta(delta_mfcc, width=9)

    # Frame-aligned prosody / spectral descriptors
    n_frames = mfcc.shape[1]
    padded_audio = np.pad(audio, (n_fft // 2, n_fft // 2), mode="constant")
    rms_list, zcr_list = [], []
    for i in range(n_frames):
        start = i * hop_length
        frame = padded_audio[start : start + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        rms_list.append(np.sqrt(np.mean(frame ** 2) + 1e-12))
        signs = np.signbit(frame)
        zcr_list.append(np.mean(signs[1:] != signs[:-1]))

    rms = np.array(rms_list, dtype=np.float32)[None, :]
    zcr = np.array(zcr_list, dtype=np.float32)[None, :]

    freqs = np.linspace(0.0, sr / 2.0, mag_spec.shape[0], dtype=np.float32)[:, None]
    mag_sum = np.sum(mag_spec, axis=0, keepdims=True) + 1e-8
    spectral_centroid = np.sum(freqs * mag_spec, axis=0, keepdims=True) / mag_sum / (sr / 2.0)

    cum_energy = np.cumsum(power_spec, axis=0)
    total_energy = cum_energy[-1:, :] + 1e-8
    rolloff_idx = np.argmax(cum_energy >= 0.85 * total_energy, axis=0)
    spectral_rolloff = (rolloff_idx.astype(np.float32) / max(mag_spec.shape[0] - 1, 1))[None, :]

    stacked = np.vstack([mfcc, delta_mfcc, delta2_mfcc, rms, zcr, spectral_centroid, spectral_rolloff]).astype(
        np.float32
    )
    return {
        "features": stacked,
        "log_mel": log_mel.astype(np.float32),
        "mfcc": mfcc,
    }


def extract_feature_matrix(file_path: str | Path) -> np.ndarray:
    """Convenience helper returning shape (FEATURE_DIM, T) for a WAV file."""
    audio, sr = load_wav(file_path)
    out = extract_speech_features(audio, sr=sr)["features"]
    return pad_or_crop_frames(out, TARGET_FRAMES)


def pad_or_crop_frames(feat: np.ndarray, target_frames: int = TARGET_FRAMES) -> np.ndarray:
    """Ensure time dimension equals target_frames."""
    cur = feat.shape[1]
    if cur == target_frames:
        return feat
    if cur < target_frames:
        return np.pad(feat, ((0, 0), (0, target_frames - cur)), mode="edge")
    return feat[:, :target_frames]


def augment_waveform(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply subtle noise, time-shift, and speed/pitch perturbation for training data augmentation."""
    if rng is None:
        rng = np.random.default_rng()
    aug = audio.copy()

    # 1. Random speed/pitch stretch (0.93x to 1.07x) via polyphase resampling
    rate = float(rng.uniform(0.93, 1.07))
    target_len = len(audio)
    new_len = max(100, int(round(target_len / rate)))
    # Resample quickly using up/down approximation
    up = int(round(100 / rate))
    aug = resample_poly(aug, up, 100).astype(np.float32)
    if len(aug) < target_len:
        aug = np.pad(aug, (0, target_len - len(aug)), mode="constant")
    else:
        aug = aug[:target_len]

    # 2. Random time shift up to +/- 0.15s
    max_shift = int(0.15 * sr)
    shift = int(rng.integers(-max_shift, max_shift + 1))
    aug = np.roll(aug, shift)

    # 3. Subtle additive Gaussian noise
    noise_amp = float(rng.uniform(0.002, 0.012)) * max(float(np.max(np.abs(aug))), 1e-4)
    aug = aug + rng.normal(0.0, noise_amp, size=len(aug)).astype(np.float32)
    return aug.astype(np.float32)
