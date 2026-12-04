"""Regression tests for the standalone inference engine."""

import numpy as np
import pandas as pd
import pytest

from demo.inference import DEMO_MODEL_NAMES

from demo.preprocessing import (
    preprocess_demo_audio,
    extract_all_features
)


@pytest.mark.parametrize(
    "model_name",
    list(DEMO_MODEL_NAMES)
)
def test_frozen_demo_predictions(
    engine,
    example_paths,
    project_root,
    model_name
):

    reference = pd.read_csv(

        project_root /

        "results/standalone_validation/"

        "standalone_end_to_end_audit.csv"
    )

    internal_name = DEMO_MODEL_NAMES[
        model_name
    ]

    reference = reference[

        reference["model"] == internal_name
    ]

    assert len(reference) == 10

    for path in example_paths:

        expected = reference.loc[

            reference["file"] == path.name,

            "standalone_prediction"
        ]

        assert len(expected) == 1

        output = engine.predict_audio(

            str(path),

            model_name
        )

        result = output["prediction"]

        assert (

            result["predicted_command"]

            == expected.iloc[0]
        )

        assert output["audio"].shape == (16000,)

        assert result["inference_ms"] >= 0

        assert result["pipeline_ms"] >= 0

        if internal_name == "SVM_RBF":

            assert result["confidence"] is None

            assert result["probabilities"] == {}

        else:

            probabilities = result["probabilities"]

            assert len(probabilities) == 10

            assert np.isclose(

                sum(probabilities.values()),

                1.0,

                atol=1e-4
            )

            assert 0 <= result["confidence"] <= 1


def test_unknown_model(engine, example_paths):

    audio, _ = preprocess_demo_audio(
        str(example_paths[0])
    )

    features = extract_all_features(
        audio[None, :]
    )

    with pytest.raises(ValueError):

        engine.predict_classifier(

            "unknown_model",

            features
        )


def test_missing_feature(engine):

    with pytest.raises(ValueError):

        engine.predict_classifier(

            "CNN",

            {"stat": np.zeros((1, 280))}
        )


def test_invalid_shape(engine):

    features = {

        "stat": np.zeros((1, 279)),

        "mfcc": np.zeros((1, 40, 101)),

        "logmel": np.zeros((1, 64, 101))
    }

    with pytest.raises(ValueError):

        engine.predict_classifier(

            "CNN",

            features
        )


def test_non_finite_features(engine):

    features = {

        "stat": np.zeros((1, 280)),

        "mfcc": np.zeros((1, 40, 101)),

        "logmel": np.zeros((1, 64, 101))
    }

    features["stat"][0, 0] = np.nan

    with pytest.raises(ValueError):

        engine.predict_classifier(

            "CNN",

            features
        )
