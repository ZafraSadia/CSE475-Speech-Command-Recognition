"""Verify trained model loading and architecture integrity."""

import pytest
import torch

from demo.models import (
    create_deep_model,
    count_parameters
)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("CNN", 504522),
        ("LSTM", 636554),
        ("CNN_Augmented", 504522)
    ]
)
def test_parameter_counts(name, expected):

    model = create_deep_model(name)

    assert count_parameters(model) == expected


def test_all_models_loaded(engine):

    assert len(engine.classical_models) == 4

    assert len(engine.deep_models) == 3

    assert all(

        record["loaded"]

        for record in engine.get_model_summary()
    )


def test_command_order(engine):

    assert engine.commands == [

        "yes", "no", "up", "down", "left",

        "right", "on", "off", "stop", "go"
    ]


@pytest.mark.parametrize(
    "name,shape",
    [
        ("CNN", (2, 1, 64, 101)),
        ("LSTM", (2, 101, 40)),
        ("CNN_Augmented", (2, 1, 64, 101))
    ]
)
def test_forward_pass(engine, name, shape):

    model = engine.deep_models[name]

    assert not model.training

    inputs = torch.zeros(
        shape,
        dtype=torch.float32
    )

    with torch.inference_mode():

        logits = model(inputs)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    assert logits.shape == (2, 10)

    assert torch.isfinite(logits).all()

    assert torch.allclose(

        probabilities.sum(dim=1),

        torch.ones(2),

        atol=1e-6
    )


def test_normalization(engine):

    assert engine.mfcc_mean.shape == (1, 40, 1)

    assert engine.mfcc_std.shape == (1, 40, 1)

    assert (engine.mfcc_std > 0).all()
