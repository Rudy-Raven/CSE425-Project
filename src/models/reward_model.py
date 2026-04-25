# src/models/reward_model.py
"""
Task 4: Reward model for RLHF-based music quality optimization.

Provides two scoring approaches:
1. Rule-based proxy reward function (no human data needed)
2. Neural reward model (trained on human scores when available)

Reward:  r = HumanScore(X_gen)  or  r = ProxyReward(X_gen)
"""
import torch
import torch.nn as nn
import numpy as np


class ProxyRewardFunction:
    """
    Rule-based reward proxy based on musical quality heuristics.
    Combines pitch diversity, rhythm quality, smoothness, and structure.
    
    Score range: [0, 5] (matching human listening scale)
    """

    def __init__(self):
        self.weights = {
            "pitch_diversity": 1.0,
            "rhythm_regularity": 1.0,
            "smoothness": 1.0,
            "note_density": 1.0,
            "repetition_penalty": 0.5,
        }

    def score(self, piano_roll):
        """
        Compute reward for a piano-roll sequence.
        
        Args:
            piano_roll: np.ndarray of shape (seq_len, 128)
            
        Returns:
            float: reward score in [0, 5]
        """
        scores = {}

        # 1. Pitch diversity: proportion of unique pitches used
        active_pitches = np.where(piano_roll.sum(axis=0) > 0)[0]
        scores["pitch_diversity"] = min(len(active_pitches) / 20.0, 1.0)

        # 2. Rhythm regularity: how evenly spaced are note onsets
        onsets = piano_roll.sum(axis=1)
        if onsets.sum() > 0:
            onset_positions = np.where(onsets > 0)[0]
            if len(onset_positions) > 1:
                intervals = np.diff(onset_positions)
                regularity = 1.0 - min(np.std(intervals) / (np.mean(intervals) + 1e-8), 1.0)
            else:
                regularity = 0.3
        else:
            regularity = 0.0
        scores["rhythm_regularity"] = regularity

        # 3. Smoothness: average pitch interval between consecutive steps
        if len(active_pitches) > 0:
            mean_pitches = []
            for t in range(piano_roll.shape[0]):
                active = np.where(piano_roll[t] > 0)[0]
                if len(active) > 0:
                    mean_pitches.append(np.mean(active))
            if len(mean_pitches) > 1:
                diffs = np.abs(np.diff(mean_pitches))
                smoothness = 1.0 - min(np.mean(diffs) / 20.0, 1.0)
            else:
                smoothness = 0.5
        else:
            smoothness = 0.0
        scores["smoothness"] = smoothness

        # 4. Note density: not too sparse, not too dense
        density = piano_roll.sum() / (piano_roll.shape[0] * piano_roll.shape[1])
        # Optimal density around 0.02-0.08
        if 0.02 <= density <= 0.08:
            density_score = 1.0
        elif density < 0.02:
            density_score = density / 0.02
        else:
            density_score = max(0, 1.0 - (density - 0.08) / 0.1)
        scores["note_density"] = density_score

        # 5. Repetition penalty: check for exact repeated patterns
        pattern_len = 4
        patterns = []
        for i in range(0, piano_roll.shape[0] - pattern_len):
            p = tuple(piano_roll[i : i + pattern_len].flatten().tolist())
            patterns.append(p)
        if patterns:
            unique_ratio = len(set(patterns)) / len(patterns)
        else:
            unique_ratio = 1.0
        scores["repetition_penalty"] = unique_ratio

        # Weighted total → scale to [0, 5]
        total = sum(
            scores[k] * self.weights[k] for k in scores
        )
        max_total = sum(self.weights.values())
        normalized = (total / max_total) * 5.0

        return normalized

    def batch_score(self, piano_rolls):
        """Score a batch of piano rolls."""
        return np.array([self.score(pr) for pr in piano_rolls])


class NeuralRewardModel(nn.Module):
    """
    Neural reward model trained on human preference scores.
    Input: piano-roll sequence → scalar reward score.
    """

    def __init__(self, input_size=128, hidden_size=128, seq_len=64):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            num_layers=1,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),  # output in [0, 1], scale to [0, 5] externally
        )

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, 128) piano-roll input
        Returns:
            (batch, 1) reward scores in [0, 1]
        """
        _, (hidden, _) = self.lstm(x)
        score = self.head(hidden[-1])
        return score * 5.0  # scale to [0, 5]
