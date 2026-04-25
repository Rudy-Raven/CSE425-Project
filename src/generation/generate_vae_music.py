# src/generation/generate_vae_music.py
"""
Task 2: Generate music from trained VAE.
Generates 10 diverse multi-genre samples by sampling z ~ N(0, I).
Also performs latent interpolation between 2 samples.
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.vae import MusicVAE
from src.generation.midi_export import piano_roll_to_midi, validate_midi
from src.config import (
    DEVICE, NUM_PITCHES, SEQ_LENGTH, OUTPUT_DIR,
    VAE_HIDDEN_SIZE, VAE_LATENT_DIM, VAE_NUM_LAYERS,
)

TASK_DIR = os.path.join(OUTPUT_DIR, "task2")
SAMPLE_DIR = os.path.join(TASK_DIR, "samples")
INTERP_DIR = os.path.join(TASK_DIR, "interpolations")
CHECKPOINT = os.path.join(TASK_DIR, "checkpoints", "vae.pth")

NUM_SAMPLES = 10
NUM_INTERP_STEPS = 5


def load_model():
    model = MusicVAE(
        input_size=NUM_PITCHES,
        hidden_size=VAE_HIDDEN_SIZE,
        latent_size=VAE_LATENT_DIM,
        num_layers=VAE_NUM_LAYERS,
    ).to(DEVICE)

    if os.path.exists(CHECKPOINT):
        model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
        print(f"Loaded VAE from {CHECKPOINT}")
    else:
        print("WARNING: No checkpoint found, using random model")

    model.eval()
    return model


def generate_random_samples(model, num_samples=NUM_SAMPLES):
    """Generate by sampling z ~ N(0, I)."""
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    print(f"\nGenerating {num_samples} VAE samples from prior...")
    with torch.no_grad():
        z = torch.randn(num_samples, VAE_LATENT_DIM).to(DEVICE)
        output = model.decode(z, SEQ_LENGTH)
        output = torch.sigmoid(output)

    for i in range(num_samples):
        piano_roll = output[i].cpu().numpy()
        filename = os.path.join(SAMPLE_DIR, f"vae_sample_{i+1}.mid")
        piano_roll_to_midi(
            piano_roll,
            filename,
            threshold=0.45,
            min_note_duration_steps=2,
            min_pitch=24,
            max_pitch=96,
        )
        info = validate_midi(filename)
        print(f"  [{i+1}/{num_samples}] {filename} — {info['notes']} notes, {info['duration']:.1f}s")


def generate_interpolations(model, num_steps=NUM_INTERP_STEPS):
    """Interpolate between two random latent points."""
    os.makedirs(INTERP_DIR, exist_ok=True)

    print(f"\nGenerating latent interpolation ({num_steps} steps)...")
    with torch.no_grad():
        z1 = torch.randn(1, VAE_LATENT_DIM).to(DEVICE)
        z2 = torch.randn(1, VAE_LATENT_DIM).to(DEVICE)

        for i in range(num_steps):
            alpha = i / (num_steps - 1)
            z_interp = (1 - alpha) * z1 + alpha * z2
            output = model.decode(z_interp, SEQ_LENGTH)
            output = torch.sigmoid(output)

            piano_roll = output.squeeze(0).cpu().numpy()
            filename = os.path.join(INTERP_DIR, f"interp_{i+1}_alpha{alpha:.2f}.mid")
            piano_roll_to_midi(
                piano_roll,
                filename,
                threshold=0.45,
                min_note_duration_steps=2,
                min_pitch=24,
                max_pitch=96,
            )
            print(f"  Interpolation {i+1}/{num_steps} (α={alpha:.2f}) → {filename}")


def main():
    model = load_model()
    generate_random_samples(model)
    generate_interpolations(model)
    print("\nVAE generation complete!")


if __name__ == "__main__":
    main()
