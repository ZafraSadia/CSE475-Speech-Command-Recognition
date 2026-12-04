"""Verify audio preprocessing and feature extraction."""

import numpy as np
import pytest
import soundfile as sf

from demo.preprocessing import (
    preprocess_demo_audio,
    extract_all_features
)


def create_signal(duration, sample_rate):

    t = np.arange(
        int(duration * sample_rate)
    ) / sample_rate

    return (

        0.4 * np.sin(2 * np.pi * 440 * t)

    ).astype(np.float32)


@pytest.mark.parametrize(
    "duration,sample_rate",
    [
        (1.0, 16000),
        (0.5, 16000),
        (3.0, 16000),
        (1.0, 8000),
        (1.0, 44100)
    ]
)
def test_valid_audio(
    tmp_path,
    duration,
    sample_rate
):

    path = tmp_path / "signal.wav"

    sf.write(

        path,

        create_signal(duration, sample_rate),

        sample_rate,

        subtype="FLOAT"
    )

    audio, metadata = preprocess_demo_audio(
        str(path)
    )

    assert audio.shape == (16000,)

    assert audio.dtype == np.float32

    assert np.isfinite(audio).all()

    assert np.abs(audio).max() <= 1.000001

    assert metadata["processed_sample_rate"] == 16000


def test_stereo_audio(tmp_path):

    path = tmp_path / "stereo.wav"

    signal = create_signal(1.0, 16000)

    stereo = np.column_stack(
        [signal, signal * 0.7]
    )

    sf.write(
        path,
        stereo,
        16000,
        subtype="FLOAT"
    )

    audio, metadata = preprocess_demo_audio(
        str(path)
    )

    assert audio.shape == (16000,)


@pytest.mark.parametrize(
    "duration,silent",
    [
        (1.0, True),
        (0.05, False),
        (16.0, False)
    ]
)
def test_invalid_audio(
    tmp_path,
    duration,
    silent
):

    path = tmp_path / "invalid.wav"

    if silent:

        signal = np.zeros(
            int(duration * 16000),
            dtype=np.float32
        )

    else:

        signal = create_signal(
            duration,
            16000
        )

    sf.write(
        path,
        signal,
        16000,
        subtype="FLOAT"
    )

    with pytest.raises(ValueError):

        preprocess_demo_audio(str(path))


def test_missing_audio():

    with pytest.raises(ValueError):

        preprocess_demo_audio(None)


def test_feature_shapes():

    audio = create_signal(
        1.0,
        16000
    )[None, :]

    features = extract_all_features(audio)

    assert features["stat"].shape == (1, 280)

    assert features["mfcc"].shape == (1, 40, 101)

    assert features["logmel"].shape == (1, 64, 101)

    for array in features.values():

        assert array.dtype == np.float32

        assert np.isfinite(array).all()
