"""Audio feature visualization for speech recognition."""

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import librosa
import librosa.display

from .preprocessing import (
    SAMPLE_RATE,
    HOP_LENGTH,
    FMIN,
    FMAX
)

def create_demo_visualization(
    audio,
    features
):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 9)
    )

    time_axis = (
        np.arange(len(audio)) /
        SAMPLE_RATE
    )

    axes[0].plot(
        time_axis,
        audio,
        color="steelblue",
        linewidth=0.8
    )

    axes[0].set_title(
        "Preprocessed Audio Waveform"
    )

    axes[0].set_xlabel(
        "Time (seconds)"
    )

    axes[0].set_ylabel(
        "Amplitude"
    )

    axes[0].set_ylim(
        -1.05,
        1.05
    )

    axes[0].grid(alpha=0.2)

    mel_image = librosa.display.specshow(
        features["logmel"][0],
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        fmin=FMIN,
        fmax=FMAX,
        cmap="magma",
        vmin=-80,
        vmax=0,
        ax=axes[1]
    )

    axes[1].set_title(
        "Log-Mel Spectrogram"
    )

    fig.colorbar(
        mel_image,
        ax=axes[1],
        format="%+2.0f dB"
    )

    mfcc_image = librosa.display.specshow(
        features["mfcc"][0],
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        x_axis="time",
        cmap="coolwarm",
        ax=axes[2]
    )

    axes[2].set_title(
        "MFCC Feature Representation"
    )

    axes[2].set_ylabel(
        "MFCC coefficient"
    )

    fig.colorbar(
        mfcc_image,
        ax=axes[2]
    )

    plt.tight_layout()

    plt.close(fig)

    return fig
