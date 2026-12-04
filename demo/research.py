"""Research results and figures for the application."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_research_assets(project_root=None):

    root = (
        Path(project_root).resolve()
        if project_root is not None
        else PROJECT_ROOT
    )

    final_results = pd.read_csv(

        root /

        "results/final_test/"

        "final_train_validation_test_comparison.csv"
    )

    performance = final_results[[

        "model",

        "train_accuracy",

        "validation_accuracy",

        "test_accuracy",

        "test_macro_f1"
    ]].copy()

    for column in performance.columns:

        if column != "model":

            performance[column] = (
                performance[column] * 100
            ).round(3)

    performance = performance.rename(columns={

        "model": "Model",

        "train_accuracy": "Train accuracy (%)",

        "validation_accuracy":
            "Validation accuracy (%)",

        "test_accuracy": "Test accuracy (%)",

        "test_macro_f1": "Test Macro F1 (%)"
    })

    snr_results = pd.read_csv(

        root /

        "results/noise_robustness/"

        "snr_accuracy_comparison_percent.csv"
    ).round(3)

    augmentation_gain = pd.read_csv(

        root /

        "results/noise_robustness/"

        "cnn_augmentation_gain.csv"
    ).round(4)

    bootstrap = pd.read_csv(

        root /

        "results/final_test/"

        "cnn_augmentation_paired_bootstrap.csv"
    ).round(4)

    equivalence = pd.read_csv(

        root /

        "results/standalone_validation/"

        "frozen_prediction_equivalence.csv"
    )

    demo_summary = pd.read_csv(

        root /

        "results/standalone_validation/"

        "standalone_demo_summary.csv"
    ).round(3)

    figures = {

        "model_performance":
            root / "figures/"
            "24_final_train_validation_test_comparison.png",

        "noise_robustness":
            root / "figures/"
            "25_all_model_noise_robustness.png",

        "augmentation_gain":
            root / "figures/"
            "26_cnn_augmentation_robustness_gain.png",

        "bootstrap_intervals":
            root / "figures/"
            "28_paired_bootstrap_confidence_intervals.png",

        "classwise_performance":
            root / "figures/"
            "29_final_classwise_deep_model_comparison.png",

        "classwise_robustness":
            root / "figures/"
            "30_classwise_robustness_0db.png"
    }

    for path in figures.values():

        if not path.is_file():

            raise FileNotFoundError(path)

    return {

        "performance": performance,

        "snr_results": snr_results,

        "augmentation_gain": augmentation_gain,

        "bootstrap": bootstrap,

        "equivalence": equivalence,

        "demo_summary": demo_summary,

        "figures": figures
    }
