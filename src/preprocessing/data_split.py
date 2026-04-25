# src/preprocessing/data_split.py
"""
Create train/test split for the music generation dataset.
Supports both piano-roll and tokenized data.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.config import (
    PROCESSED_DIR, TRAIN_SPLIT_DIR, TRAIN_RATIO, PIANO_ROLL_DIR
)


def split_piano_roll_data(data_path=None, train_ratio=TRAIN_RATIO, seed=42):
    """
    Split piano-roll sequences into train and test sets.
    
    Args:
        data_path: path to train_sequences.npy
        train_ratio: fraction for training
        seed: random seed
    """
    if data_path is None:
        data_path = os.path.join(PROCESSED_DIR, "train_sequences.npy")

    data = np.load(data_path)
    print(f"Loaded data: {data.shape}")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(data))
    split_idx = int(len(data) * train_ratio)

    train_data = data[indices[:split_idx]]
    test_data = data[indices[split_idx:]]

    os.makedirs(TRAIN_SPLIT_DIR, exist_ok=True)

    train_path = os.path.join(TRAIN_SPLIT_DIR, "train_sequences.npy")
    test_path = os.path.join(TRAIN_SPLIT_DIR, "test_sequences.npy")

    np.save(train_path, train_data)
    np.save(test_path, test_data)

    print(f"Train: {train_data.shape} → {train_path}")
    print(f"Test:  {test_data.shape} → {test_path}")

    return train_data, test_data


def split_tokenized_data(data_path=None, train_ratio=TRAIN_RATIO, seed=42):
    """Split tokenized sequences for Transformer training."""
    if data_path is None:
        data_path = os.path.join(PROCESSED_DIR, "tokenized_sequences.npy")

    if not os.path.exists(data_path):
        print(f"Tokenized data not found at {data_path}")
        return None, None

    data = np.load(data_path)
    print(f"Loaded tokenized data: {data.shape}")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(data))
    split_idx = int(len(data) * train_ratio)

    train_data = data[indices[:split_idx]]
    test_data = data[indices[split_idx:]]

    os.makedirs(TRAIN_SPLIT_DIR, exist_ok=True)

    train_path = os.path.join(TRAIN_SPLIT_DIR, "train_tokens.npy")
    test_path = os.path.join(TRAIN_SPLIT_DIR, "test_tokens.npy")

    np.save(train_path, train_data)
    np.save(test_path, test_data)

    print(f"Train tokens: {train_data.shape} → {train_path}")
    print(f"Test tokens:  {test_data.shape} → {test_path}")

    return train_data, test_data


def assign_genre_labels(piano_roll_dir=None, num_genres=5, seed=42):
    """
    Assign genre proxy labels to piano-roll files based on clustering.
    Returns a mapping of filename → genre_id.
    """
    if piano_roll_dir is None:
        piano_roll_dir = PIANO_ROLL_DIR

    files = sorted(f for f in os.listdir(piano_roll_dir) if f.endswith(".npy"))
    
    # Extract features for each piano roll
    features = []
    valid_files = []
    for fname in files:
        arr = np.load(os.path.join(piano_roll_dir, fname))
        if arr.shape[0] < 10:
            continue
        
        # Feature: mean pitch activation, note density, pitch range
        active = arr > 0
        note_density = active.sum() / arr.shape[0]
        pitch_activations = active.sum(axis=0)
        active_pitches = np.where(pitch_activations > 0)[0]
        
        if len(active_pitches) == 0:
            continue
            
        mean_pitch = np.mean(active_pitches)
        pitch_range = active_pitches[-1] - active_pitches[0]
        
        features.append([note_density, mean_pitch, pitch_range])
        valid_files.append(fname)
    
    if len(features) == 0:
        return {}
    
    features = np.array(features, dtype=np.float32)
    
    # Simple K-means-like clustering
    rng = np.random.default_rng(seed)
    
    # Normalize features
    means = features.mean(axis=0)
    stds = features.std(axis=0) + 1e-8
    normalized = (features - means) / stds
    
    # Assign to genres based on quantiles of first feature
    genre_names = ["Classical", "Jazz", "Rock", "Pop", "Electronic"]
    quantiles = np.linspace(0, 1, num_genres + 1)
    
    scores = normalized[:, 0]  # use note density as primary signal
    thresholds = np.quantile(scores, quantiles)
    
    labels = {}
    for i, fname in enumerate(valid_files):
        for g in range(num_genres):
            if scores[i] <= thresholds[g + 1]:
                labels[fname] = {"genre_id": g, "genre_name": genre_names[g]}
                break
        else:
            labels[fname] = {"genre_id": num_genres - 1, "genre_name": genre_names[-1]}
    
    # Save labels
    import json
    label_path = os.path.join(PROCESSED_DIR, "genre_labels.json")
    with open(label_path, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"Genre labels saved to {label_path}")
    print(f"Distribution: {dict(zip(genre_names, [sum(1 for v in labels.values() if v['genre_id']==i) for i in range(num_genres)]))}")
    
    return labels


if __name__ == "__main__":
    print("=" * 50)
    print("Splitting piano-roll data...")
    split_piano_roll_data()
    
    print("\n" + "=" * 50)
    print("Assigning genre labels...")
    assign_genre_labels()
    
    print("\n" + "=" * 50)
    print("Splitting tokenized data...")
    split_tokenized_data()
