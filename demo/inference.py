"""
Portable speech command recognition inference engine.

Supports four classical machine learning classifiers
and three trained deep-learning classifiers.

No model training, dataset downloading, or Google
Colab runtime dependencies are required.
"""

from pathlib import Path

import json
import time

import joblib
import numpy as np
import torch

from .models import create_deep_model

from .preprocessing import (
    preprocess_demo_audio,
    extract_all_features
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


MODEL_FILES = {

    "Dummy":
        "models/baseline/dummy_classifier.joblib",

    "Logistic_Regression":
        "models/baseline/logistic_regression.joblib",

    "SVM_RBF":
        "models/baseline/svm_rbf.joblib",

    "Random_Forest":
        "models/baseline/random_forest.joblib",

    "CNN":
        "models/deep_learning/CNN_best.pt",

    "LSTM":
        "models/deep_learning/LSTM_best.pt",

    "CNN_Augmented":
        "models/deep_learning/CNN_Augmented_best.pt"
}


DEMO_MODEL_NAMES = {

    "Augmented CNN": "CNN_Augmented",

    "Original CNN": "CNN",

    "Bidirectional LSTM": "LSTM",

    "Support Vector Machine": "SVM_RBF",

    "Random Forest": "Random_Forest",

    "Logistic Regression": "Logistic_Regression",

    "Dummy Classifier": "Dummy"
}


CLASSICAL_MODEL_NAMES = (

    "Dummy",

    "Logistic_Regression",

    "SVM_RBF",

    "Random_Forest"
)


DEEP_MODEL_NAMES = (

    "CNN",

    "LSTM",

    "CNN_Augmented"
)


class SpeechCommandEngine:

    def __init__(
        self,
        project_root=None,
        device=None
    ):

        self.project_root = (

            Path(project_root).resolve()

            if project_root is not None

            else PROJECT_ROOT
        )

        self.device = torch.device(

            device

            if device is not None

            else (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):

            raise RuntimeError(
                "CUDA was requested but is unavailable."
            )

        self.classical_models = {}

        self.deep_models = {}

        self.checkpoint_metadata = {}

        self._load_configuration()

        self._load_models()


    def _load_configuration(self):

        mapping_path = (

            self.project_root /

            "config/label_mapping.json"
        )

        with open(
            mapping_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.label_mapping = json.load(file)

        if sorted(
            self.label_mapping.values()
        ) != list(range(10)):

            raise ValueError(
                "Invalid command label mapping."
            )

        self.commands = [

            command

            for command, label in sorted(

                self.label_mapping.items(),

                key=lambda item: item[1]
            )
        ]

        normalization_path = (

            self.project_root /

            "config/lstm_mfcc_normalization.npz"
        )

        with np.load(
            normalization_path,
            allow_pickle=False
        ) as normalization:

            self.mfcc_mean = (

                normalization["mean"]

                .astype(np.float32)
            )

            self.mfcc_std = (

                normalization["std"]

                .astype(np.float32)
            )

        if self.mfcc_mean.shape != (1, 40, 1):

            raise ValueError(
                "Invalid MFCC mean dimensions."
            )

        if self.mfcc_std.shape != (1, 40, 1):

            raise ValueError(
                "Invalid MFCC standard deviation dimensions."
            )

        if not np.isfinite(
            self.mfcc_mean
        ).all():

            raise ValueError(
                "Invalid MFCC mean values."
            )

        if (
            not np.isfinite(
                self.mfcc_std
            ).all()

            or not (
                self.mfcc_std > 0
            ).all()
        ):

            raise ValueError(
                "Invalid MFCC standard deviations."
            )


    def _load_models(self):

        for model_name in CLASSICAL_MODEL_NAMES:

            path = (

                self.project_root /

                MODEL_FILES[model_name]
            )

            if not path.is_file():

                raise FileNotFoundError(path)

            # Load only trusted project artifacts.

            model = joblib.load(path)

            if not np.array_equal(

                model.classes_,

                np.arange(10)

            ):

                raise ValueError(

                    f"Class order mismatch: "
                    f"{model_name}"
                )

            feature_count = getattr(
                model,
                "n_features_in_",
                None
            )

            if feature_count not in (
                None,
                280
            ):

                raise ValueError(

                    f"Feature count mismatch: "
                    f"{model_name}"
                )

            self.classical_models[
                model_name
            ] = model


        for model_name in DEEP_MODEL_NAMES:

            path = (

                self.project_root /

                MODEL_FILES[model_name]
            )

            if not path.is_file():

                raise FileNotFoundError(path)

            checkpoint = torch.load(

                path,

                map_location="cpu",

                weights_only=True
            )

            if list(
                checkpoint["commands"]
            ) != self.commands:

                raise ValueError(

                    f"Command mapping mismatch: "
                    f"{model_name}"
                )

            model = create_deep_model(
                model_name
            )

            model.load_state_dict(

                checkpoint["model_state_dict"],

                strict=True
            )

            model = model.to(self.device)

            model.eval()

            self.deep_models[
                model_name
            ] = model

            self.checkpoint_metadata[
                model_name
            ] = {

                "epoch": int(
                    checkpoint["epoch"]
                ),

                "validation_accuracy": float(
                    checkpoint["validation_accuracy"]
                ),

                "validation_macro_f1": float(
                    checkpoint["validation_macro_f1"]
                )
            }


    def resolve_model_name(
        self,
        model_name
    ):

        internal_name = DEMO_MODEL_NAMES.get(

            model_name,

            model_name
        )

        if internal_name not in MODEL_FILES:

            raise ValueError(

                f"Unsupported model: "
                f"{model_name}"
            )

        return internal_name


    def validate_features(
        self,
        features
    ):

        expected_shapes = {

            "stat": (280,),

            "mfcc": (40, 101),

            "logmel": (64, 101)
        }

        validated = {}

        sample_count = None

        for key, expected in (
            expected_shapes.items()
        ):

            if key not in features:

                raise ValueError(
                    f"Missing feature: {key}"
                )

            array = np.asarray(

                features[key],

                dtype=np.float32
            )

            if array.shape[1:] != expected:

                raise ValueError(

                    f"Invalid {key} shape: "
                    f"{array.shape}"
                )

            if array.shape[0] == 0:

                raise ValueError(
                    "Empty feature batch."
                )

            if not np.isfinite(array).all():

                raise ValueError(

                    f"Non-finite values "
                    f"in {key}."
                )

            if sample_count is None:

                sample_count = array.shape[0]

            elif array.shape[0] != sample_count:

                raise ValueError(
                    "Inconsistent feature batch sizes."
                )

            validated[key] = array

        return validated


    def predict_deep(
        self,
        model,
        X,
        batch_size=128
    ):

        model.eval()

        predictions = []

        probabilities = []

        with torch.inference_mode():

            for start in range(

                0,

                len(X),

                batch_size
            ):

                batch = np.array(

                    X[start:start + batch_size],

                    dtype=np.float32,

                    copy=True
                )

                inputs = torch.from_numpy(

                    batch

                ).to(self.device)

                logits = model(inputs)

                probs = torch.softmax(

                    logits,

                    dim=1
                )

                predictions.append(

                    probs.argmax(dim=1)

                    .cpu().numpy()
                )

                probabilities.append(

                    probs.cpu().numpy()
                )

        return (

            np.concatenate(predictions),

            np.concatenate(probabilities)
        )


    def predict_classifier(
        self,
        model_name,
        features
    ):

        model_name = self.resolve_model_name(
            model_name
        )

        features = self.validate_features(
            features
        )

        if model_name in self.classical_models:

            model = self.classical_models[
                model_name
            ]

            predictions = model.predict(

                features["stat"]
            )

            # Preserve the original evaluation behavior.

            return predictions, None


        if model_name == "LSTM":

            X = (

                features["mfcc"]

                - self.mfcc_mean

            ) / self.mfcc_std

            X = X.transpose(0, 2, 1)

        else:

            X = (

                features["logmel"]

                / 40.0 + 1.0

            )[:, None, :, :]


        return self.predict_deep(

            self.deep_models[model_name],

            X
        )


    def predict_features(
        self,
        features,
        display_model_name="Augmented CNN"
    ):

        model_name = self.resolve_model_name(
            display_model_name
        )

        start = time.perf_counter()

        predictions, probabilities = (

            self.predict_classifier(

                model_name,

                features
            )
        )

        if len(predictions) != 1:

            raise ValueError(
                "Single-recording prediction expected."
            )

        predicted_label = int(
            predictions[0]
        )

        probability_map = {}

        if probabilities is not None:

            scores = probabilities[0]

            probability_map = {

                command.upper(): float(scores[i])

                for i, command in enumerate(
                    self.commands
                )
            }

        elif model_name in self.classical_models:

            model = self.classical_models[
                model_name
            ]

            if hasattr(model, "predict_proba"):

                scores = model.predict_proba(

                    features["stat"]

                )[0]

                for label, score in zip(

                    model.classes_,

                    scores
                ):

                    probability_map[

                        self.commands[
                            int(label)
                        ].upper()

                    ] = float(score)


        elapsed = (

            time.perf_counter() - start

        ) * 1000


        prediction = self.commands[

            predicted_label

        ].upper()

        confidence = probability_map.get(

            prediction,

            None
        )


        if probability_map:

            scores = np.asarray(

                list(probability_map.values())
            )

            if (
                not np.isfinite(scores).all()

                or (scores < 0).any()

                or (scores > 1).any()

                or not np.isclose(

                    scores.sum(),

                    1.0,

                    atol=1e-4
                )
            ):

                raise ValueError(
                    "Invalid probability distribution."
                )


        return {

            "model": display_model_name,

            "internal_model_name": model_name,

            "predicted_label": predicted_label,

            "predicted_command": prediction,

            "confidence": confidence,

            "probabilities": probability_map,

            "inference_ms": elapsed
        }


    def predict_audio(
        self,
        audio_path,
        display_model_name="Augmented CNN"
    ):

        start = time.perf_counter()

        audio, metadata = preprocess_demo_audio(

            audio_path
        )

        features = extract_all_features(

            audio[None, :]
        )

        result = self.predict_features(

            features,

            display_model_name
        )

        result["pipeline_ms"] = (

            time.perf_counter() - start

        ) * 1000

        return {

            "prediction": result,

            "metadata": metadata,

            "audio": audio,

            "features": features
        }


    def get_model_summary(self):

        records = []

        for display_name, model_name in (
            DEMO_MODEL_NAMES.items()
        ):

            probability_available = (

                model_name in self.deep_models

                or hasattr(

                    self.classical_models.get(
                        model_name
                    ),

                    "predict_proba"
                )
            )

            records.append({

                "model": display_name,

                "internal_name": model_name,

                "loaded": (

                    model_name in self.deep_models

                    or

                    model_name in self.classical_models
                ),

                "probability_available":
                    probability_available,

                "device": (

                    str(self.device)

                    if model_name in self.deep_models

                    else "cpu"
                )
            })

        return records
