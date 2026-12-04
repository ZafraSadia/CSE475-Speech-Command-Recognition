"""Standalone Gradio application for CSE 475."""

from pathlib import Path

import gradio as gr
import pandas as pd

from .inference import (
    SpeechCommandEngine,
    DEMO_MODEL_NAMES
)

from .callbacks import ApplicationCallbacks

from .research import load_research_assets


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_app(engine=None):

    if engine is None:

        engine = SpeechCommandEngine()

    callbacks = ApplicationCallbacks(engine)

    root = engine.project_root

    research = load_research_assets(root)

    example_paths = sorted(
        (root / "demo/examples").glob(
            "example_*.wav"
        )
    )

    examples = [

        [
            str(path),
            "Augmented CNN"
        ]

        for path in example_paths
    ]

    example_labels = [

        path.stem.replace(
            "example_",
            ""
        ).upper()

        for path in example_paths
    ]

    with gr.Blocks(

        title="Speech Command Recognition",

        analytics_enabled=False,

        fill_width=True

    ) as app:

        gr.Markdown("""
# Speech Command Recognition

### CSE 475 — Machine Learning | Project 01

East West University

A comparative machine learning and deep learning
system for recognizing ten spoken English commands.

**Supported commands:**

YES | NO | UP | DOWN | LEFT | RIGHT |
ON | OFF | STOP | GO

Record one command clearly or upload an audio file.
For best results, use approximately one second of speech.
""")

        with gr.Tabs():

            # ================================================
            # TAB 1: SPEECH RECOGNITION
            # ================================================

            with gr.Tab("Speech Recognition"):

                with gr.Row():

                    with gr.Column(scale=1):

                        audio_input = gr.Audio(

                            sources=[
                                "microphone",
                                "upload"
                            ],

                            type="filepath",

                            format="wav",

                            interactive=True,

                            label="Record or upload speech"
                        )

                        model_input = gr.Dropdown(

                            choices=list(
                                DEMO_MODEL_NAMES.keys()
                            ),

                            value="Augmented CNN",

                            label="Recognition model"
                        )

                        with gr.Row():

                            recognize_button = gr.Button(

                                "Recognize Command",

                                variant="primary"
                            )

                            clear_button = gr.Button(
                                "Clear"
                            )

                        gr.Markdown("""
**Recording tips**

- Speak one supported command.
- Avoid long pauses.
- Keep the microphone reasonably close.
- Upload an audio file if recording is unavailable.
""")

                    with gr.Column(scale=1):

                        prediction_output = gr.Markdown(
                            "Record or upload speech to begin."
                        )

                        confidence_output = gr.Label(

                            num_top_classes=10,

                            label="Class probabilities"
                        )

                        gr.Markdown("""
Confidence is unavailable for the SVM.

The available scores are not calibrated
probabilities of prediction correctness.
""")

                processed_audio_output = gr.Audio(

                    label="Processed one-second audio",

                    interactive=False
                )

                visualization_output = gr.Plot(

                    label="Audio feature analysis"
                )

                with gr.Accordion(

                    "Technical details",

                    open=False

                ):

                    metadata_output = gr.JSON(

                        label="Preprocessing and inference"
                    )

                gr.Examples(

                    examples=examples,

                    inputs=[
                        audio_input,
                        model_input
                    ],

                    example_labels=example_labels,

                    label="Dataset audio examples",

                    cache_examples=False
                )

                recognize_button.click(

                    fn=callbacks.recognize,

                    inputs=[
                        audio_input,
                        model_input
                    ],

                    outputs=[
                        prediction_output,
                        confidence_output,
                        visualization_output,
                        metadata_output,
                        processed_audio_output
                    ],

                    api_name="recognize"
                )

                clear_button.click(

                    fn=callbacks.clear,

                    inputs=None,

                    outputs=[
                        audio_input,
                        model_input,
                        prediction_output,
                        confidence_output,
                        visualization_output,
                        metadata_output,
                        processed_audio_output
                    ],

                    api_name="clear_recognition"
                )


            # ================================================
            # TAB 2: CNN COMPARISON
            # ================================================

            with gr.Tab("CNN Comparison"):

                gr.Markdown("""
## Original CNN vs Noise-Augmented CNN

Compare both trained CNN models using the
same speech recording.

Try quiet and noisy audio samples to observe
differences in their predictions and confidence.
""")

                comparison_audio = gr.Audio(

                    sources=[
                        "microphone",
                        "upload"
                    ],

                    type="filepath",

                    format="wav",

                    interactive=True,

                    label="Comparison audio"
                )

                comparison_button = gr.Button(

                    "Compare CNN Models",

                    variant="primary"
                )

                comparison_output = gr.Dataframe(

                    interactive=False,

                    label="CNN prediction comparison"
                )

                comparison_button.click(

                    fn=callbacks.compare_cnns,

                    inputs=comparison_audio,

                    outputs=comparison_output,

                    api_name="compare_cnns"
                )

                gr.Examples(

                    examples=[
                        [str(path)]
                        for path in example_paths
                    ],

                    inputs=[comparison_audio],

                    example_labels=example_labels,

                    cache_examples=False,

                    label="Comparison audio examples"
                )

                gr.Markdown("""
### Experimental noise robustness

The augmented CNN achieved 88.57% accuracy
at 0 dB SNR compared with 79.63% for the
original CNN.

A single recording cannot establish comparative
model robustness. Consult the full experimental
results for the evaluated noise conditions.
""")

                gr.Image(

                    value=str(
                        research["figures"][
                            "augmentation_gain"
                        ]
                    ),

                    label="Experimental augmentation gain",

                    interactive=False
                )


            # ================================================
            # TAB 3: RESEARCH RESULTS
            # ================================================

            with gr.Tab("Research Results"):

                gr.Markdown("""
## Research findings

| Dataset property | Value |
|---|---:|
| Selected recordings | 38,546 |
| Unique speaker IDs | 2,492 |
| Training recordings | 30,769 |
| Validation recordings | 3,703 |
| Independent test recordings | 4,074 |
| Test speakers | 239 |
| Evaluated classifiers | 7 |
| Speaker overlap | Zero |
| Experimental test predictions | 313,698 |

### Major findings

- Original CNN test accuracy: **97.40%**
- Augmented CNN test accuracy: **97.32%**
- Augmented CNN accuracy at 0 dB: **88.57%**
- Augmentation gain at 0 dB: **8.95 percentage points**

The augmented CNN was selected using validation
Macro F1 before independent final testing.
""")

                gr.Dataframe(

                    value=research["performance"],

                    interactive=False,

                    label="Final model performance"
                )

                gr.Image(

                    value=str(
                        research["figures"][
                            "model_performance"
                        ]
                    ),

                    label="Model performance comparison",

                    interactive=False
                )

                gr.Markdown("## Noise robustness")

                gr.Dataframe(

                    value=research["snr_results"],

                    interactive=False,

                    label="Accuracy (%) across SNR conditions"
                )

                gr.Image(

                    value=str(
                        research["figures"][
                            "noise_robustness"
                        ]
                    ),

                    label="Noise robustness comparison",

                    interactive=False
                )

                gr.Dataframe(

                    value=research["augmentation_gain"],

                    interactive=False,

                    label="CNN augmentation gain"
                )

                gr.Image(

                    value=str(
                        research["figures"][
                            "augmentation_gain"
                        ]
                    ),

                    label="Augmentation benefit",

                    interactive=False
                )

                gr.Markdown("""
## Statistical analysis

Paired speaker-level bootstrap analysis:

- 239 independent test speakers
- 5,000 bootstrap iterations
- 95% confidence intervals
- Positive intervals at 20, 10, 5 and 0 dB

At 0 dB, the accuracy gain was 8.947 percentage
points, with a 95% interval of [7.9285, 9.9900].

The original-recording interval includes zero.

These findings do not establish formal equivalence.
Confidence intervals are not adjusted for
multiple comparisons.
""")

                gr.Dataframe(

                    value=research["bootstrap"],

                    interactive=False,

                    label="Paired bootstrap results"
                )

                gr.Image(

                    value=str(
                        research["figures"][
                            "bootstrap_intervals"
                        ]
                    ),

                    label="Bootstrap confidence intervals",

                    interactive=False
                )

                with gr.Accordion(

                    "Class-wise performance",

                    open=False

                ):

                    gr.Image(

                        value=str(
                            research["figures"][
                                "classwise_performance"
                            ]
                        ),

                        interactive=False,

                        label="Class-wise test performance"
                    )

                    gr.Image(

                        value=str(
                            research["figures"][
                                "classwise_robustness"
                            ]
                        ),

                        interactive=False,

                        label="Class-wise robustness at 0 dB"
                    )

                with gr.Accordion(

                    "Standalone implementation verification",

                    open=False

                ):

                    gr.Markdown("""
### Prediction integrity

All 28,518 standalone original-test predictions
matched the frozen experimental predictions.

All seven trained model files remained unchanged.
""")

                    gr.Dataframe(

                        value=research["equivalence"],

                        interactive=False,

                        label="Frozen prediction equivalence"
                    )

                    gr.Dataframe(

                        value=research["demo_summary"],

                        interactive=False,

                        label="Demo inference verification"
                    )


            # ================================================
            # TAB 4: ABOUT
            # ================================================

            with gr.Tab("About the Project"):

                gr.Markdown("""
## Project overview

This academic project investigates speech command
recognition using traditional machine learning,
deep learning and background noise augmentation.

### Dataset

Google Speech Commands v0.02

Ten selected English speech commands, with
speaker-independent training, validation and
test partitions.

### Evaluated models

1. Dummy Classifier
2. Logistic Regression
3. Random Forest
4. Support Vector Machine
5. Convolutional Neural Network
6. Bidirectional LSTM
7. Noise-Augmented CNN

### Audio preprocessing

- Mono audio
- 16,000 Hz sample rate
- One-second processed duration
- Peak normalization
- Right zero-padding or energy-based cropping

### Feature representations

| Representation | Dimensions |
|---|---|
| Statistical MFCC | 280 |
| Sequential MFCC | 40 x 101 |
| Log-Mel spectrogram | 64 x 101 |

### Model architectures

**CNN**

Four convolutional blocks with adaptive pooling.
504,522 trainable parameters.

**Bidirectional LSTM**

Two recurrent layers, 128 hidden units per
direction, mean and max temporal pooling.
636,554 trainable parameters.

### Experimental methodology

- Speaker-independent data partitioning
- Validation-based model selection
- Independent final test evaluation
- Controlled SNR noise experiments
- Paired speaker-level bootstrap analysis
- Frozen model integrity verification

### Limitations

- Only ten predefined English commands
- No explicit unknown-word classifier
- No dedicated silence class
- Uncalibrated confidence estimates
- Limited held-out noise sources
- Single training seed
- Unequal completed CNN training epochs
- Live microphone performance may differ from
  dataset performance

This system is an academic prototype and is
not designed for safety-critical control.
""")

                gr.Dataframe(

                    value=pd.DataFrame(engine.get_model_summary()),

                    interactive=False,

                    label="Loaded models and inference devices"
                )

    return app
