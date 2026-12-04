"""
Standalone audio preprocessing and feature extraction.

Functions recovered from the final verified experimental
notebook. No training or dataset loading is required.
"""

from pathlib import Path
import numpy as np
import librosa
import json
from scipy.fft import dct
import librosa as librosa


PROJECT_ROOT = Path(__file__).resolve().parents[1]

with open(
    PROJECT_ROOT / "config/feature_config.json",
    "r",
    encoding="utf-8"
) as file:

    FEATURE_CONFIG = json.load(file)

FMAX = FEATURE_CONFIG['fmax']
FMIN = FEATURE_CONFIG['fmin']
HOP_LENGTH = FEATURE_CONFIG['hop_length']
N_FFT = FEATURE_CONFIG['n_fft']
N_MELS = FEATURE_CONFIG['n_mels']
N_MFCC = FEATURE_CONFIG['n_mfcc']
SAMPLE_RATE = FEATURE_CONFIG['sample_rate']
TARGET_LENGTH = FEATURE_CONFIG['target_length']
WIN_LENGTH = FEATURE_CONFIG['win_length']


def preprocess_demo_audio(audio_path):

    if audio_path is None:
        raise ValueError(
            "Please record or upload an audio file."
        )

    audio, original_sr = librosa.load(
        audio_path,
        sr=None,
        mono=True
    )

    audio = np.asarray(
        audio,
        dtype=np.float32
    )

    if len(audio) == 0:
        raise ValueError("Empty audio recording.")

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio values.")

    original_duration = (
        len(audio) / original_sr
    )

    if original_duration > 15:
        raise ValueError(
            "Please provide a recording under 15 seconds."
        )

    if original_sr != SAMPLE_RATE:

        audio = librosa.resample(
            audio,
            orig_sr=original_sr,
            target_sr=SAMPLE_RATE
        )

    if len(audio) < 1600:

        raise ValueError(
            "Audio is too short. "
            "Please record a complete command."
        )

    original_peak = float(
        np.max(np.abs(audio))
    )

    if original_peak < 1e-5:

        raise ValueError(
            "No usable audio signal detected."
        )

    processing_method = "Original duration"

    selected_start = 0

    if len(audio) > TARGET_LENGTH:

        energy = audio.astype(
            np.float64
        ) ** 2

        cumulative = np.concatenate([
            [0.0],
            np.cumsum(energy)
        ])

        window_energy = (
            cumulative[TARGET_LENGTH:] -
            cumulative[:-TARGET_LENGTH]
        )

        selected_start = int(
            np.argmax(window_energy)
        )

        audio = audio[
            selected_start:
            selected_start + TARGET_LENGTH
        ]

        processing_method = (
            "Highest-energy one-second window"
        )

    elif len(audio) < TARGET_LENGTH:

        audio = np.pad(
            audio,
            (0, TARGET_LENGTH - len(audio)),
            mode="constant"
        )

        processing_method = "Zero-right-padding"

    peak = float(
        np.max(np.abs(audio))
    )

    audio = (
        audio / max(peak, 1e-10)
    ).astype(np.float32)

    assert audio.shape == (16000,)
    assert np.isfinite(audio).all()
    assert np.abs(audio).max() <= 1.000001

    metadata = {
        "original_sample_rate": int(original_sr),

        "original_duration_seconds":
            round(original_duration, 4),

        "processed_sample_rate":
            SAMPLE_RATE,

        "processed_duration_seconds":
            len(audio) / SAMPLE_RATE,

        "selected_start_seconds":
            round(selected_start / SAMPLE_RATE, 4),

        "processing_method":
            processing_method,

        "original_peak":
            original_peak
    }

    return audio, metadata


def extract_logmel_batch(audio_batch):

    audio_batch = np.asarray(
        audio_batch,
        dtype=np.float32
    )

    assert audio_batch.ndim == 2
    assert audio_batch.shape[1] == TARGET_LENGTH

    mel = librosa.feature.melspectrogram(
        y=audio_batch,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window="hann",
        center=True,
        pad_mode="constant",
        power=2.0,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX
    )

    logmel = 10.0 * np.log10(
        np.maximum(mel, 1e-10)
    )

    reference = logmel.max(
        axis=(-2, -1),
        keepdims=True
    )

    logmel = logmel - reference

    logmel = np.maximum(
        logmel,
        -80.0
    )

    return logmel.astype(np.float32)


def extract_mfcc_batch(audio_batch):

    logmel = extract_logmel_batch(audio_batch)

    mfcc = dct(
        logmel,
        type=2,
        axis=-2,
        norm="ortho"
    )[:, :N_MFCC, :]

    return mfcc.astype(np.float32)


def extract_statistical_mfcc(mfcc):

    global_mean = mfcc.mean(axis=-1)
    global_std = mfcc.std(axis=-1)

    segments = np.array_split(
        mfcc,
        5,
        axis=-1
    )

    segment_means = [
        segment.mean(axis=-1)
        for segment in segments
    ]

    statistical = np.concatenate(
        [
            global_mean,
            global_std,
            *segment_means
        ],
        axis=1
    )

    return statistical.astype(np.float32)


def extract_all_features(audio_batch):

    logmel = extract_logmel_batch(
        audio_batch
    )

    mfcc = dct(
        logmel,
        type=2,
        axis=-2,
        norm="ortho"
    )[:, :N_MFCC, :].astype(np.float32)

    statistical = extract_statistical_mfcc(
        mfcc
    )

    return {
        "stat": statistical,
        "mfcc": mfcc,
        "logmel": logmel
    }
