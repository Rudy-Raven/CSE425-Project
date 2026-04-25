# src/generation/generate_autoencoder_music.py
"""
Task 1: Generate music from trained LSTM Autoencoder.
Generates 10 MIDI samples by encoding real data + adding latent noise.
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.autoencoder import LSTMAutoencoder
from src.generation.midi_export import piano_roll_to_midi, validate_midi
from src.config import (
    DEVICE, NUM_PITCHES, SEQ_LENGTH, OUTPUT_DIR,
    AE_HIDDEN_SIZE, AE_LATENT_DIM, AE_NUM_LAYERS, PROCESSED_DIR,
    TRAIN_SPLIT_DIR,
)

TASK_DIR = os.path.join(OUTPUT_DIR, "task1")
SAMPLE_DIR = os.path.join(TASK_DIR, "samples")
CHECKPOINT = os.path.join(TASK_DIR, "checkpoints", "autoencoder.pth")

LATENT_NOISE_STD = 0.25
NUM_SAMPLES = 10


def load_model():
    model = LSTMAutoencoder(
        input_size=NUM_PITCHES,
        hidden_size=AE_HIDDEN_SIZE,
        latent_size=AE_LATENT_DIM,
        num_layers=AE_NUM_LAYERS,
    ).to(DEVICE)
    
    if os.path.exists(CHECKPOINT):
        # Load with flexibility for architecture changes
        state = torch.load(CHECKPOINT, map_location=DEVICE)
        try:
            model.load_state_dict(state, strict=False)
        except Exception:
            print("Warning: checkpoint shape mismatch, using fresh model")
    else:
        print("WARNING: No checkpoint found, using random model")
    
    model.eval()
    return model


def load_data():
    train_path = os.path.join(TRAIN_SPLIT_DIR, "train_sequences.npy")
    if os.path.exists(train_path):
        return np.load(train_path).astype(np.float32)
    return np.load(os.path.join(PROCESSED_DIR, "train_sequences.npy")).astype(np.float32)


def generate():
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    model = load_model()
    data = load_data()

    rng = np.random.default_rng(42)
    indices = rng.choice(len(data), size=NUM_SAMPLES, replace=False)

    print(f"Generating {NUM_SAMPLES} MIDI samples from Autoencoder...")
    for i, idx in enumerate(indices):
        x = torch.tensor(data[idx], dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            z = model.encode(x)
            noise = torch.randn_like(z) * LATENT_NOISE_STD
            z_new = z + noise
            output = model.decode(z_new, SEQ_LENGTH)
            output = torch.sigmoid(output)

        piano_roll = output.squeeze(0).cpu().numpy()
        filename = os.path.join(SAMPLE_DIR, f"ae_sample_{i+1}.mid")
        piano_roll_to_midi(
            piano_roll,
            filename,
            threshold=0.45,
            min_note_duration_steps=2,
            min_pitch=24,
            max_pitch=96,
        )

        info = validate_midi(filename)
        print(f"  [{i+1}/{NUM_SAMPLES}] {filename} — {info['notes']} notes, {info['duration']:.1f}s")

    print("Autoencoder generation complete!")


if __name__ == "__main__":
    generate()