# Speech Command Recognition

CSE 475 — Machine Learning | Project 01
East West University

## Project Overview

This project investigates speech command recognition
using traditional machine learning, deep learning,
and controlled background noise augmentation.

The system recognizes ten predefined English speech
commands and evaluates classifier performance under
original and noisy recording conditions.

## Supported Commands

YES | NO | UP | DOWN | LEFT | RIGHT | ON | OFF | STOP | GO

## Key Features

- Seven evaluated classifiers
- Speaker-independent dataset partitioning
- Statistical and sequential MFCC features
- Log-Mel spectrogram features
- CNN and bidirectional LSTM architectures
- SNR-controlled background noise augmentation
- Independent final test evaluation
- Paired speaker-level bootstrap analysis
- Interactive Gradio demonstration
- Audio waveform and spectrogram visualization
- Frozen model integrity verification

## Dataset

Google Speech Commands v0.02

| Property | Value |
|---|---:|
| Selected recordings | 38,546 |
| Unique speakers | 2,492 |
| Speech commands | 10 |
| Sample rate | 16,000 Hz |
| Processed duration | 1 second |
| Training recordings | 30,769 |
| Validation recordings | 3,703 |
| Test recordings | 4,074 |
| Training speakers | 2,008 |
| Validation speakers | 245 |
| Test speakers | 239 |
| Speaker overlap | Zero |

The complete dataset and large generated feature arrays
are excluded from this repository.

Dataset download:
https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz

Dataset paper:
https://arxiv.org/abs/1804.03209

## Methodology

1. Dataset collection and integrity verification
2. Exploratory data analysis
3. Official speaker-independent dataset splitting
4. Audio preprocessing and normalization
5. MFCC and Log-Mel feature extraction
6. Traditional classifier training
7. CNN and bidirectional LSTM training
8. Background noise augmentation
9. Validation-based model selection
10. Independent final test evaluation
11. Noise robustness experiments
12. Statistical and class-wise analysis
13. Interactive application development

## Feature Representations

| Feature | Shape per recording |
|---|---|
| Preprocessed waveform | 16000 |
| Statistical MFCC | 280 |
| Sequential MFCC | 40 x 101 |
| Log-Mel spectrogram | 64 x 101 |

## Models

- Dummy Classifier
- Logistic Regression
- Support Vector Machine (RBF)
- Random Forest
- Convolutional Neural Network
- Bidirectional Long Short-Term Memory
- Noise-Augmented CNN

## Final Results

| Model | Validation Accuracy | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|
| CNN Augmented | 96.95% | 97.32% | 97.31% |
| CNN | 96.79% | 97.40% | 97.39% |
| BiLSTM | 95.46% | 95.14% | 95.13% |
| SVM RBF | 74.21% | 72.48% | 72.61% |
| Random Forest | 65.27% | 63.33% | 63.18% |
| Logistic Regression | 64.62% | 62.71% | 62.66% |
| Dummy | 10.72% | 10.28% | 1.87% |

The original CNN achieved the highest original-recording
test accuracy.

The augmented CNN was selected using validation macro
F1 before independent final testing.

## Noise Robustness

| Condition | CNN | Augmented CNN | Gain (pp) |
|---|---:|---:|---:|
| Original | 97.3981% | 97.3245% | -0.0736 |
| 30 dB | 96.5758% | 96.7108% | +0.1350 |
| 20 dB | 95.0049% | 95.8149% | +0.8100 |
| 10 dB | 91.4826% | 94.1335% | +2.6510 |
| 5 dB | 87.1379% | 91.6789% | +4.5410 |
| 0 dB | 79.6269% | 88.5739% | +8.9470 |

The augmented CNN achieved 93.38% mean noisy-test
accuracy compared with 89.97% for the original CNN.

At 0 dB, augmentation reduced the relative error rate
by approximately 43.9%.

## Statistical Analysis

Paired speaker-level bootstrap analysis was conducted
using 239 test speakers and 5,000 iterations.

At 0 dB, the augmentation accuracy gain was 8.947
percentage points, with a 95% confidence interval
of [7.9285, 9.9900].

Positive augmentation benefits were observed at
20, 10, 5 and 0 dB.

The confidence intervals for original recordings
and 30 dB included zero.

The supplementary recording-level exact McNemar
test on original recordings yielded p = 0.830373.

These results support improved noise robustness
without a statistically detectable difference in
original-recording accuracy. They do not establish
formal equivalence.

Confidence intervals were not adjusted for multiple
comparisons.

## Experimental Integrity

- Original test predictions: 28,518
- Noisy test predictions: 285,180
- Total test predictions: 313,698
- Noisy test conditions: 10
- Model-condition evaluations: 70
- All seven model hashes preserved
- No speaker overlap
- Experimental integrity audit: PASS

## Interactive Demonstration

The notebook contains a Gradio application with:

- Audio upload and microphone input components
- Seven-model selection
- Command prediction
- Class probabilities, where available
- Inference timing
- Processed audio playback
- Waveform visualization
- MFCC visualization
- Log-Mel spectrogram visualization
- CNN comparison
- Research results

Audio upload, backend inference and visualization
have been successfully verified.

Live microphone recording remains under investigation.

## Repository Structure

    notebooks/          Complete experimental notebook
    config/             Experiment configurations
    data/               Metadata and supporting labels
    demo/               Demonstration artifacts
    models/             Saved trained classifiers
    figures/            Research visualizations
    results/            Experimental results

## Getting Started

Clone the repository:

    git clone https://github.com/ZafraSadia/CSE475-Speech-Command-Recognition.git

Install Git LFS and retrieve the large model files:

    git lfs install
    git lfs pull

Open the notebook in Google Colab.

The original notebook uses Google Drive paths and
requires the dataset and generated artifacts for full
experimental reproduction.

The standalone application is not yet included.

## Limitations

- Ten predefined English commands
- No explicit unknown-word class
- No explicit silence classification class
- Uncalibrated model confidence estimates
- Limited held-out background noise sources
- Single training seed
- Unequal completed training epochs between CNN variants
- Microphone performance may differ from dataset results
- No formal equivalence testing
- Not intended for safety-critical control

## Conclusion

Convolutional neural networks substantially outperform
the evaluated traditional machine learning classifiers
for the selected speech command recognition task.

Controlled background noise augmentation improves
robustness under the evaluated noisy conditions,
particularly at low signal-to-noise ratios.

## Academic Use

This repository contains an academic machine learning
project developed for CSE 475.

The original dataset remains subject to its own
licensing and attribution requirements.

## Project Status

Research experiments: Completed

Interactive inference pipeline: Verified

Live microphone recording: Under investigation

Standalone application packaging: Pending

## Research Visualizations

### Class Distribution

![Class Distribution](figures/01_class_distribution.png)

### Final Model Performance

![Final Model Performance](figures/24_final_train_validation_test_comparison.png)

### Noise Robustness

![Noise Robustness](figures/25_all_model_noise_robustness.png)

### Augmentation Benefit

![Augmentation Benefit](figures/26_cnn_augmentation_robustness_gain.png)

### Statistical Confidence Intervals

![Statistical Confidence Intervals](figures/28_paired_bootstrap_confidence_intervals.png)

<!-- STANDALONE_FINAL_STATUS -->
## Standalone application — verified status

The standalone implementation is complete. Earlier pending-status statements in this README are historical and superseded by this section.

From a trusted clone with Git LFS model files downloaded, use a Python 3.13 environment:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -v
python run_demo.py --device cpu
```

For CPU-only Linux installation, install `torch==2.14.1` from the official PyTorch CPU wheel index before installing the requirements. `python run_demo.py --check` verifies construction without launching. `--share` creates a temporary authenticated Gradio link; default launch is local. No training data or retraining is required for inference.

Verified results: 39 automated tests passed in the recovered Colab environment and in an isolated Linux CPU environment. All seven trained model hashes match the originals. The standalone engine matched all 28,518 frozen original-test predictions. CPU/CUDA agreement was 384/384 deep-model comparisons; the four classical models contributed 512 CPU/CPU comparisons. All 70 audio pipeline comparisons matched. Live microphone recordings LEFT and RIGHT yielded three correct model predictions in the manual demonstration.

These checks do not establish live-speech population accuracy or Windows installation compatibility. Confidence scores are uncalibrated; the application recognizes ten predefined commands and has no explicit unknown-word class. See `results/standalone_validation/` for evidence. The model artifacts are trusted project files; never load arbitrary untrusted joblib checkpoints.
