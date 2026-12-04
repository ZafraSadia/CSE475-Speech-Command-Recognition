"""Shared fixtures for standalone application tests."""

from pathlib import Path

import pytest

from demo.inference import SpeechCommandEngine


@pytest.fixture(scope="session")
def project_root():

    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def engine():

    return SpeechCommandEngine(device="cpu")


@pytest.fixture(scope="session")
def example_paths(project_root):

    paths = sorted(

        (project_root / "demo/examples")

        .glob("example_*.wav")
    )

    assert len(paths) == 10

    return paths
