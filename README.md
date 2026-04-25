<<<<<<< HEAD
# Music Generation using Unsupervised Machine Learning

CSE425 Project - Task 1

## Overview
This project implements an LSTM Autoencoder for unsupervised music generation using MIDI data.

## Pipeline
- MIDI preprocessing (PrettyMIDI)
- Piano-roll conversion
- Sequence generation (64x128)
- LSTM Autoencoder training
- Music generation

## Project Structure
- src/preprocessing → data processing
- src/models → LSTM autoencoder
- src/training → training script
- src/generation → music generation

## Notes
- Large datasets and outputs are excluded via .gitignore
- Model trained on subset of MAESTRO dataset
=======
# Unsupervised Neural Network for Multi-Genre Music Generation

**Course:** CSE425/EEE474 — Neural Networks  
**Project Type:** Unsupervised Generative Models for Music

## Overview

This project implements deep unsupervised generative models capable of generating novel music pieces across multiple genres. It includes four progressively complex tasks:

| Task | Model | Description |
|------|-------|-------------|
| Task 1 (Easy) | LSTM Autoencoder | Single-genre reconstruction & generation |
| Task 2 (Medium) | Variational Autoencoder (VAE) | Multi-genre diverse generation with latent interpolation |
| Task 3 (Hard) | Music Transformer | Long-horizon autoregressive generation |
| Task 4 (Advanced) | RLHF Tuning | Human preference optimization |

## Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset

We use the **MAESTRO Dataset v3.0.0** (Classical Piano MIDI):
- Download: https://magenta.tensorflow.org/datasets/maestro
- Place MIDI files in `data/raw_midi/maestro-v3.0.0/`

## How to Run

### 1. Preprocessing

```bash
# Convert MIDI to piano rolls
python -m src.preprocessing.piano_roll

# Build sequences
python -m src.preprocessing.sequence_builder

# Create train/test split + genre labels
python -m src.preprocessing.data_split

# Tokenize MIDI for Transformer (auto-runs during training if needed)
```

### 2. Training

```bash
# Task 1: LSTM Autoencoder
python -m src.training.train_autoencoder

# Task 2: VAE
python -m src.training.train_vae

# Task 3: Transformer
python -m src.training.train_transformer

# Baselines (Random + Markov)
python -m src.training.train_baselines

# Task 4: RLHF (requires trained VAE from Task 2)
python -m src.training.train_rlhf
```

### 3. Generation

```bash
# Generate from Autoencoder (10 samples)
python -m src.generation.generate_autoencoder_music

# Generate from VAE (10 samples + interpolations)
python -m src.generation.generate_vae_music

# Generate from Transformer (10 compositions)
python -m src.generation.generate_transformer_music
```

### 4. Evaluation

```bash
# Run all metrics across all models
python -m src.evaluation.evaluate_all

# Generate all plots
python -m src.evaluation.plot_results

# Generate/analyze human survey
python -m src.evaluation.survey_template
```

## Project Structure

```
music-generation-unsupervised/
├── README.md
├── requirements.txt
├── data/
│   ├── raw_midi/                 # Original MIDI files
│   ├── processed/                # Piano rolls, sequences, tokens
│   └── train_test_split/         # Train/test splits
├── notebooks/
│   ├── preprocessing.ipynb
│   └── baseline_markov.ipynb
├── src/
│   ├── config.py                 # All hyperparameters & paths
│   ├── preprocessing/
│   │   ├── midi_parser.py        # MIDI loading & metadata
│   │   ├── tokenizer.py          # Event tokenization (Transformer)
│   │   ├── piano_roll.py         # Piano roll conversion
│   │   ├── sequence_builder.py   # Fixed-length windowing
│   │   └── data_split.py         # Train/test split
│   ├── models/
│   │   ├── autoencoder.py        # Task 1: LSTM Autoencoder
│   │   ├── vae.py                # Task 2: Variational Autoencoder
│   │   ├── transformer.py        # Task 3: Music Transformer
│   │   ├── baselines.py          # Random + Markov Chain
│   │   └── reward_model.py       # Task 4: Reward model
│   ├── training/
│   │   ├── train_ae.py
│   │   ├── train_vae.py
│   │   ├── train_transformer.py
│   │   ├── train_baselines.py
│   │   └── train_rlhf.py
│   ├── evaluation/
│   │   ├── metrics.py            # Core metrics
│   │   ├── pitch_histogram.py    # Pitch analysis
│   │   ├── rhythm_score.py       # Rhythm analysis
│   │   ├── evaluate_all.py       # Master evaluation
│   │   ├── plot_results.py       # Plot generation
│   │   └── survey_template.py    # Human survey
│   └── generation/
│       ├── midi_export.py        # MIDI export utilities
│       ├── generate_autoencoder_music.py
│       ├── generate_vae_music.py
│       ├── generate_transformer_music.py
│       └── sample_latent.py      # Latent space exploration
├── outputs/
│   ├── task1/                    # AE checkpoints, samples, plots
│   ├── task2/                    # VAE checkpoints, samples, plots
│   ├── task3/                    # Transformer checkpoints, samples, plots
│   ├── task4/                    # RLHF before/after, plots
│   ├── baselines/                # Random + Markov samples
│   ├── plots/                    # All comparison plots
│   └── survey_results/           # Human listening survey
└── report/
    ├── final_report.tex
    ├── references.bib
    └── architecture_diagrams/
```

## Evaluation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| Pitch Histogram Similarity | H(p,q) = Σ\|pᵢ - qᵢ\| | L1 distance between pitch distributions |
| Rhythm Diversity | D = #unique_durations / #total_notes | Proportion of unique durations |
| Repetition Ratio | R = #repeated_patterns / #total_patterns | Fraction of repeated patterns |
| Perplexity | exp(L_TR / T) | For Transformer only |
| Human Score | [1, 5] | From listening survey |

## References

- MAESTRO Dataset: Hawthorne et al., 2019
- β-VAE: Higgins et al., 2017
- Music Transformer: Huang et al., 2018
- RLHF: Christiano et al., 2017
>>>>>>> 84c7e51 (Initial commit with updated code and files)
