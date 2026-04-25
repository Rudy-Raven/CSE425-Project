# src/training/train_ae.py
"""
Task 1: Train LSTM Autoencoder for Single-Genre Music Generation.

Loss: L_AE = Σ ‖x_t - x̂_t‖²
"""
import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.autoencoder import LSTMAutoencoder
from src.config import (
    DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    AE_HIDDEN_SIZE, AE_LATENT_DIM, AE_NUM_LAYERS,
    NUM_PITCHES, PROCESSED_DIR, OUTPUT_DIR, TRAIN_SPLIT_DIR,
)

# ─── Paths ──────────────────────────────────────────────────────────
TASK_DIR = os.path.join(OUTPUT_DIR, "task1")
CHECKPOINT_DIR = os.path.join(TASK_DIR, "checkpoints")
PLOT_DIR = os.path.join(TASK_DIR, "plots")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def load_data():
    """Load train/test data."""
    train_path = os.path.join(TRAIN_SPLIT_DIR, "train_sequences.npy")
    test_path = os.path.join(TRAIN_SPLIT_DIR, "test_sequences.npy")

    if os.path.exists(train_path):
        train_data = np.load(train_path)
        test_data = np.load(test_path)
    else:
        # Fall back to full dataset
        data_path = os.path.join(PROCESSED_DIR, "train_sequences.npy")
        data = np.load(data_path)
        split = int(len(data) * 0.8)
        train_data = data[:split]
        test_data = data[split:]

    print(f"Train: {train_data.shape}, Test: {test_data.shape}")
    return train_data, test_data


def train():
    print(f"Device: {DEVICE}")
    train_data, test_data = load_data()

    train_tensor = torch.tensor(train_data, dtype=torch.float32)
    test_tensor = torch.tensor(test_data, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_tensor), batch_size=BATCH_SIZE, shuffle=False)

    model = LSTMAutoencoder(
        input_size=NUM_PITCHES,
        hidden_size=AE_HIDDEN_SIZE,
        latent_size=AE_LATENT_DIM,
        num_layers=AE_NUM_LAYERS,
    ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "test_loss": []}

    print(f"\nTraining LSTM Autoencoder for {EPOCHS} epochs...")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(EPOCHS):
        # ── Train ──
        model.train()
        train_loss = 0
        for (x,) in train_loader:
            x = x.to(DEVICE)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, x)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_tensor)

        # ── Evaluate ──
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for (x,) in test_loader:
                x = x.to(DEVICE)
                output = model(x)
                loss = criterion(output, x)
                test_loss += loss.item() * x.size(0)
        test_loss /= len(test_tensor)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.6f} | Test Loss: {test_loss:.6f}")

    # ── Save ──
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "autoencoder.pth"))
    print(f"\nModel saved to {CHECKPOINT_DIR}/autoencoder.pth")

    # Save history
    with open(os.path.join(TASK_DIR, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Plot loss curve ──
    plt.figure(figsize=(10, 6))
    plt.plot(history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(history["test_loss"], label="Test Loss", linewidth=2, linestyle="--")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("MSE Loss", fontsize=12)
    plt.title("Task 1: LSTM Autoencoder — Reconstruction Loss", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "loss_curve.png"), dpi=150)
    plt.close()
    print(f"Loss curve saved to {PLOT_DIR}/loss_curve.png")

    return model, history


if __name__ == "__main__":
    train()
