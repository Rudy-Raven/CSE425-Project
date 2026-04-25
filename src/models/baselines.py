# src/models/baselines.py
"""
Baseline models for comparison:
1. Random Note Generator (Naive)
2. Markov Chain Music Model
"""
import numpy as np
import json
import os


class RandomNoteGenerator:
    """
    Naive baseline: generates random notes uniformly.
    No learning — pure random generation.
    """

    def __init__(self, num_pitches=128, note_probability=0.05):
        self.num_pitches = num_pitches
        self.note_probability = note_probability

    def generate(self, seq_len=64, num_samples=1, seed=None):
        """
        Generate random piano-roll sequences.
        
        Returns:
            np.ndarray of shape (num_samples, seq_len, num_pitches)
        """
        rng = np.random.default_rng(seed)
        samples = rng.random((num_samples, seq_len, self.num_pitches))
        samples = (samples < self.note_probability).astype(np.float32)
        return samples


class MarkovChainModel:
    """
    First-order Markov chain on pitch transitions.
    Learns transition probabilities from training data.
    """

    def __init__(self, num_pitches=128):
        self.num_pitches = num_pitches
        # Transition matrix: P(next_pitch | current_pitch)
        self.transition_matrix = np.zeros((num_pitches, num_pitches), dtype=np.float64)
        # Initial pitch distribution
        self.initial_distribution = np.zeros(num_pitches, dtype=np.float64)
        self.fitted = False

    def fit(self, piano_rolls):
        """
        Fit Markov chain from piano-roll data.
        
        Args:
            piano_rolls: np.ndarray of shape (N, seq_len, num_pitches)
        """
        print("Fitting Markov chain model...")
        
        for roll in piano_rolls:
            # Extract active pitches at each time step
            for t in range(len(roll)):
                active = np.where(roll[t] > 0)[0]
                if len(active) == 0:
                    continue

                if t == 0:
                    for p in active:
                        self.initial_distribution[p] += 1
                else:
                    prev_active = np.where(roll[t - 1] > 0)[0]
                    if len(prev_active) == 0:
                        continue
                    for pa in prev_active:
                        for ca in active:
                            self.transition_matrix[pa, ca] += 1

        # Normalize
        row_sums = self.transition_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # avoid division by zero
        self.transition_matrix /= row_sums

        init_sum = self.initial_distribution.sum()
        if init_sum > 0:
            self.initial_distribution /= init_sum
        else:
            self.initial_distribution = np.ones(self.num_pitches) / self.num_pitches

        self.fitted = True
        print("Markov chain fitted.")

    def generate(self, seq_len=64, num_samples=1, max_notes_per_step=4, seed=None):
        """
        Generate piano-roll sequences using the Markov chain.
        
        Returns:
            np.ndarray of shape (num_samples, seq_len, num_pitches)
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted before generation.")

        rng = np.random.default_rng(seed)
        samples = np.zeros((num_samples, seq_len, self.num_pitches), dtype=np.float32)

        for s in range(num_samples):
            # Sample initial pitch
            current_pitch = rng.choice(self.num_pitches, p=self.initial_distribution)
            samples[s, 0, current_pitch] = 1.0

            for t in range(1, seq_len):
                # Sample number of simultaneous notes
                n_notes = rng.integers(1, max_notes_per_step + 1)

                probs = self.transition_matrix[current_pitch]
                if probs.sum() == 0:
                    probs = self.initial_distribution

                for _ in range(n_notes):
                    next_pitch = rng.choice(self.num_pitches, p=probs)
                    samples[s, t, next_pitch] = 1.0

                # Update current pitch (use the last sampled)
                active_pitches = np.where(samples[s, t] > 0)[0]
                current_pitch = rng.choice(active_pitches)

        return samples

    def save(self, path):
        """Save model parameters."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            transition_matrix=self.transition_matrix,
            initial_distribution=self.initial_distribution,
        )
        print(f"Markov model saved to {path}")

    def load(self, path):
        """Load model parameters."""
        data = np.load(path)
        self.transition_matrix = data["transition_matrix"]
        self.initial_distribution = data["initial_distribution"]
        self.fitted = True
        print(f"Markov model loaded from {path}")
