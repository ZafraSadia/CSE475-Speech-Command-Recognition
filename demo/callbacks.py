"""Application callbacks for speech command recognition."""

import threading

import gradio as gr
import pandas as pd

from .preprocessing import (
    SAMPLE_RATE,
    preprocess_demo_audio,
    extract_all_features
)

from .visualization import (
    create_demo_visualization
)


class ApplicationCallbacks:

    def __init__(self, engine):

        self.engine = engine

        self.inference_lock = threading.RLock()


    def recognize(self, audio_path, selected_model):

        try:

            with self.inference_lock:

                output = self.engine.predict_audio(
                    audio_path,
                    selected_model
                )

                result = output["prediction"]

                audio = output["audio"]

                features = output["features"]

                metadata = dict(output["metadata"])

                confidence = result["confidence"]

                if confidence is None:

                    confidence_text = (
                        "Unavailable for this classifier"
                    )

                else:

                    confidence_text = (
                        f"{confidence * 100:.2f}%"
                    )

                summary = f"""
# Predicted command: {result['predicted_command']}

**Model:** {selected_model}

**Model confidence:** {confidence_text}

**Model inference time:** {result['inference_ms']:.2f} ms

**Preprocessing + inference:** {result['pipeline_ms']:.2f} ms

Model confidence scores are not calibrated probabilities
of correctness.

This system selects from ten predefined commands.
Unknown words and background-only recordings may
produce incorrect predictions.
"""

                figure = create_demo_visualization(
                    audio,
                    features
                )

                metadata.update({

                    "selected_model": selected_model,

                    "predicted_command":
                        result["predicted_command"],

                    "confidence": confidence,

                    "confidence_calibrated": False,

                    "inference_ms": round(
                        result["inference_ms"],
                        4
                    ),

                    "pipeline_ms": round(
                        result["pipeline_ms"],
                        4
                    ),

                    "device": (
                        str(self.engine.device)
                        if result["internal_model_name"]
                        in self.engine.deep_models
                        else "cpu"
                    )
                })

                return (
                    summary,
                    result["probabilities"] or None,
                    figure,
                    metadata,
                    (SAMPLE_RATE, audio)
                )

        except ValueError as error:

            raise gr.Error(str(error)) from error

        except Exception as error:

            print(
                "Recognition error:",
                type(error).__name__,
                str(error)
            )

            raise gr.Error(
                "Recognition failed. Please check the audio "
                "file or consult the application logs."
            ) from error


    def compare_cnns(self, audio_path):

        try:

            with self.inference_lock:

                audio, metadata = preprocess_demo_audio(
                    audio_path
                )

                features = extract_all_features(
                    audio[None, :]
                )

                records = []

                for model_name in [
                    "Original CNN",
                    "Augmented CNN"
                ]:

                    prediction = (
                        self.engine.predict_features(
                            features,
                            model_name
                        )
                    )

                    records.append({

                        "Model": model_name,

                        "Predicted command":
                            prediction["predicted_command"],

                        "Confidence (%)": round(
                            prediction["confidence"] * 100,
                            2
                        ),

                        "Inference (ms)": round(
                            prediction["inference_ms"],
                            2
                        )
                    })

                return pd.DataFrame(records)

        except ValueError as error:

            raise gr.Error(str(error)) from error

        except Exception as error:

            print(
                "CNN comparison error:",
                type(error).__name__,
                str(error)
            )

            raise gr.Error(
                "CNN comparison failed. "
                "Please check the application logs."
            ) from error


    @staticmethod
    def clear():

        return (
            None,
            "Augmented CNN",
            "",
            None,
            None,
            None,
            None
        )
