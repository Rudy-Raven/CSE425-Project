# src/training/train_baselines.py
"""
Train and evaluate baseline models:
1. Random Note Generator
2. Markov Chain Music Model
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.baselines import RandomNoteGenerator, MarkovChainModel
from src.config import PROCESSED_DIR, OUTPUT_DIR, TRAIN_SPLIT_DIR
from src.generation.midi_export import piano_roll_to_midi

# ─── Paths ──────────────────────────────────────────────────────────
BASELINE_DIR = os.path.join(OUTPUT_DIR, "baselines")
RANDOM_DIR = os.path.join(BASELINE_DIR, "random")
MARKOV_DIR = os.path.join(BASELINE_DIR, "markov")

os.makedirs(RANDOM_DIR, exist_ok=True)
os.makedirs(MARKOV_DIR, exist_ok=True)


def load_data():
    """Load training data for fitting baselines."""
    train_path = os.path.join(TRAIN_SPLIT_DIR, "train_sequences.npy")
    if os.path.exists(train_path):
        return np.load(train_path)
    return np.load(os.path.join(PROCESSED_DIR, "train_sequences.npy"))


def run_random_baseline(num_samples=5):
    """Generate random baseline samples."""
    print("=" * 50)
    print("Random Note Generator Baseline")
    print("=" * 50)

    generator = RandomNoteGenerator(note_probability=0.03)
    samples = generator.generate(seq_len=64, num_samples=num_samples, seed=42)

    for i in range(num_samples):
        filename = os.path.join(RANDOM_DIR, f"random_{i+1}.mid")
        piano_roll_to_midi(samples[i], filename)
        print(f"Saved: {filename}")

    return samples


def run_markov_baseline(num_samples=5):
    """Fit Markov chain and generate samples."""
    print("\n" + "=" * 50)
    print("Markov Chain Baseline")
    print("=" * 50)

    data = load_data()
    print(f"Fitting on {len(data)} sequences...")

    # Use subset for faster fitting
    subset = data[:5000] if len(data) > 5000 else data

    model = MarkovChainModel()
    model.fit(subset)
    model.save(os.path.join(MARKOV_DIR, "markov_model.npz"))

    samples = model.generate(seq_len=64, num_samples=num_samples, seed=42)

    for i in range(num_samples):
        filename = os.path.join(MARKOV_DIR, f"markov_{i+1}.mid")
        piano_roll_to_midi(samples[i], filename)
        print(f"Saved: {filename}")

    return samples


if __name__ == "__main__":
    run_random_baseline()
    run_markov_baseline()
    print("\nBaseline generation complete!")
