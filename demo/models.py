"""
Standalone speech command recognition model architectures.

Architectures extracted directly from the original
CSE 475 experimental notebook.

No model training is performed in this module.
"""

import torch
import torch.nn as nn


class SpeechCNN(nn.Module):

    def __init__(self, num_classes=10):

        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),

            # Block 3
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            # Block 4
            nn.Conv2d(
                128, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20)
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (4, 4)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 4 * 4,
                128
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(0.40),

            nn.Linear(
                128,
                num_classes
            )
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


class SpeechLSTM(nn.Module):

    def __init__(
        self,
        input_size=40,
        hidden_size=128,
        num_layers=2,
        num_classes=10
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.25
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                hidden_size * 4,
                128
            ),

            nn.LayerNorm(128),

            nn.ReLU(inplace=True),

            nn.Dropout(0.40),

            nn.Linear(
                128,
                num_classes
            )
        )

    def forward(self, x):

        sequence_output, _ = self.lstm(x)

        mean_features = sequence_output.mean(
            dim=1
        )

        max_features = sequence_output.max(
            dim=1
        ).values

        combined = torch.cat(
            [mean_features, max_features],
            dim=1
        )

        logits = self.classifier(
            combined
        )

        return logits

MODEL_ARCHITECTURES = {
    "CNN": SpeechCNN,
    "LSTM": SpeechLSTM,
    "CNN_Augmented": SpeechCNN
}


def create_deep_model(model_name):

    if model_name not in MODEL_ARCHITECTURES:

        raise ValueError(
            f"Unsupported deep model: {model_name}"
        )

    return MODEL_ARCHITECTURES[model_name]()


def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
