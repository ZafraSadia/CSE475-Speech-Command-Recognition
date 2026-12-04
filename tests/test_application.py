"""Standalone Gradio interface and callback tests."""

import gradio as gr

from demo.app import build_app

from demo.callbacks import ApplicationCallbacks

from demo.research import load_research_assets


def test_recognition_callback(
    engine,
    project_root
):

    callbacks = ApplicationCallbacks(engine)

    path = (

        project_root /

        "demo/examples/example_yes.wav"
    )

    result = callbacks.recognize(

        str(path),

        "Augmented CNN"
    )

    assert len(result) == 5

    summary, scores, figure, metadata, audio = result

    assert metadata["predicted_command"] == "YES"

    assert len(scores) == 10

    assert figure is not None

    assert audio[0] == 16000

    assert audio[1].shape == (16000,)


def test_comparison_callback(
    engine,
    project_root
):

    callbacks = ApplicationCallbacks(engine)

    path = (

        project_root /

        "demo/examples/example_right.wav"
    )

    result = callbacks.compare_cnns(str(path))

    assert result.shape == (2, 4)

    assert result["Predicted command"].tolist() == [

        "RIGHT",

        "RIGHT"
    ]


def test_clear_callback():

    result = ApplicationCallbacks.clear()

    assert len(result) == 7

    assert result[0] is None

    assert result[1] == "Augmented CNN"


def test_research_assets(project_root):

    research = load_research_assets(
        project_root
    )

    assert len(research["performance"]) == 7

    assert len(research["snr_results"]) == 7

    assert len(research["bootstrap"]) == 6

    assert len(research["figures"]) == 6

    assert (

        research["equivalence"][
            "mismatched_predictions"
        ].sum() == 0
    )


def test_application_components(engine):

    app = build_app(engine)

    assert isinstance(app, gr.Blocks)

    config = app.get_config_file()

    tabs = [

        item.get("props", {}).get("label")

        for item in config["components"]

        if item["type"] in {"tabitem", "tab"}
    ]

    assert set(tabs) == {

        "Speech Recognition",

        "CNN Comparison",

        "Research Results",

        "About the Project"
    }

    audio_inputs = [

        item

        for item in config["components"]

        if item["type"] == "audio"

        and item["props"].get("interactive") is True
    ]

    assert len(audio_inputs) == 2

    for component in audio_inputs:

        sources = component["props"]["sources"]

        assert "microphone" in sources

        assert "upload" in sources
