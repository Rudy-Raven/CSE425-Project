# src/training/train_vae.py
"""
Task 2: Train Variational Autoencoder for Multi-Genre Music Generation.

Loss: L_VAE = L_recon + β · D_KL(q_φ(z|X) ‖ p(z))
"""
import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.vae import MusicVAE
from src.config import (
    DEVICE, BATCH_SIZE, LEARNING_RATE,
    VAE_HIDDEN_SIZE, VAE_LATENT_DIM, VAE_NUM_LAYERS, VAE_BETA, VAE_EPOCHS,
    NUM_PITCHES, PROCESSED_DIR, OUTPUT_DIR, TRAIN_SPLIT_DIR,
)

# ─── Paths ──────────────────────────────────────────────────────────
TASK_DIR = os.path.join(OUTPUT_DIR, "task2")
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
        data_path = os.path.join(PROCESSED_DIR, "train_sequences.npy")
        data = np.load(data_path)
        split = int(len(data) * 0.8)
        train_data = data[:split]
        test_data = data[split:]

    print(f"Train: {train_data.shape}, Test: {test_data.shape}")
    return train_data, test_data


def train():
    print(f"Device: {DEVICE}")
    print(f"β (KL weight): {VAE_BETA}")
    
    train_data, test_data = load_data()

    train_tensor = torch.tensor(train_data, dtype=torch.float32)
    test_tensor = torch.tensor(test_data, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_tensor), batch_size=BATCH_SIZE, shuffle=False)

    model = MusicVAE(
        input_size=NUM_PITCHES,
        hidden_size=VAE_HIDDEN_SIZE,
        latent_size=VAE_LATENT_DIM,
        num_layers=VAE_NUM_LAYERS,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    history = {
        "train_total": [], "train_recon": [], "train_kl": [],
        "test_total": [], "test_recon": [], "test_kl": [],
    }

    print(f"\nTraining MusicVAE for {VAE_EPOCHS} epochs...")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(VAE_EPOCHS):
        # ── Train ──
        model.train()
        epoch_total, epoch_recon, epoch_kl = 0, 0, 0
        n_train = 0

        for (x,) in train_loader:
            x = x.to(DEVICE)
            optimizer.zero_grad()

            reconstruction, mu, logvar = model(x)
            total_loss, recon_loss, kl_loss = MusicVAE.vae_loss(
                x, reconstruction, mu, logvar, beta=VAE_BETA
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_total += total_loss.item() * x.size(0)
            epoch_recon += recon_loss.item() * x.size(0)
            epoch_kl += kl_loss.item() * x.size(0)
            n_train += x.size(0)

        history["train_total"].append(epoch_total / n_train)
        history["train_recon"].append(epoch_recon / n_train)
        history["train_kl"].append(epoch_kl / n_train)

        # ── Evaluate ──
        model.eval()
        test_total, test_recon, test_kl = 0, 0, 0
        n_test = 0

        with torch.no_grad():
            for (x,) in test_loader:
                x = x.to(DEVICE)
                reconstruction, mu, logvar = model(x)
                total_loss, recon_loss, kl_loss = MusicVAE.vae_loss(
                    x, reconstruction, mu, logvar, beta=VAE_BETA
                )
                test_total += total_loss.item() * x.size(0)
                test_recon += recon_loss.item() * x.size(0)
                test_kl += kl_loss.item() * x.size(0)
                n_test += x.size(0)

        history["test_total"].append(test_total / n_test)
        history["test_recon"].append(test_recon / n_test)
        history["test_kl"].append(test_kl / n_test)

        scheduler.step(test_total / n_test)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1}/{VAE_EPOCHS} | "
                f"Train [Total: {history['train_total'][-1]:.6f}, Recon: {history['train_recon'][-1]:.6f}, KL: {history['train_kl'][-1]:.4f}] | "
                f"Test [Total: {history['test_total'][-1]:.6f}]"
            )

    # ── Save ──
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "vae.pth"))
    print(f"\nModel saved to {CHECKPOINT_DIR}/vae.pth")

    with open(os.path.join(TASK_DIR, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Plot loss curves ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(history["train_total"], label="Train", linewidth=2)
    axes[0].plot(history["test_total"], label="Test", linewidth=2, linestyle="--")
    axes[0].set_title("Total VAE Loss", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["train_recon"], label="Train Recon", linewidth=2, color="green")
    axes[1].plot(history["test_recon"], label="Test Recon", linewidth=2, linestyle="--", color="green")
    axes[1].set_title("Reconstruction Loss", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(history["train_kl"], label="Train KL", linewidth=2, color="red")
    axes[2].plot(history["test_kl"], label="Test KL", linewidth=2, linestyle="--", color="red")
    axes[2].set_title("KL Divergence", fontsize=13)
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Task 2: VAE Training — Loss Components", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "vae_loss_curves.png"), dpi=150)
    plt.close()
    print(f"Loss curves saved to {PLOT_DIR}/vae_loss_curves.png")

    return model, history


if __name__ == "__main__":
    train()
