# src/evaluation/plot_results.py
"""
Generate all plots for the project report:
- Loss curves for all tasks
- Metric comparison bar charts
- Latent space visualization (VAE)
- Before/after RLHF comparison
"""
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.config import OUTPUT_DIR

PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


def plot_ae_loss():
    """Plot Task 1 Autoencoder loss curve."""
    path = os.path.join(OUTPUT_DIR, "task1", "train_history.json")
    if not os.path.exists(path):
        print("No AE history found, skipping.")
        return
    
    with open(path) as f:
        h = json.load(f)
    
    plt.figure(figsize=(10, 6))
    plt.plot(h["train_loss"], label="Train Loss", linewidth=2, color="#3498db")
    plt.plot(h["test_loss"], label="Test Loss", linewidth=2, linestyle="--", color="#e74c3c")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("MSE Loss", fontsize=12)
    plt.title("Task 1: LSTM Autoencoder — Reconstruction Loss", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "task1_loss.png"), dpi=150)
    plt.close()
    print("✓ Task 1 loss curve")


def plot_vae_loss():
    """Plot Task 2 VAE loss curves (total, recon, KL)."""
    path = os.path.join(OUTPUT_DIR, "task2", "train_history.json")
    if not os.path.exists(path):
        print("No VAE history found, skipping.")
        return
    
    with open(path) as f:
        h = json.load(f)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(h["train_total"], label="Train", linewidth=2, color="#3498db")
    axes[0].plot(h["test_total"], label="Test", linewidth=2, linestyle="--", color="#e74c3c")
    axes[0].set_title("Total VAE Loss", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(h["train_recon"], label="Train", linewidth=2, color="#2ecc71")
    axes[1].plot(h["test_recon"], label="Test", linewidth=2, linestyle="--", color="#27ae60")
    axes[1].set_title("Reconstruction Loss", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(h["train_kl"], label="Train", linewidth=2, color="#9b59b6")
    axes[2].plot(h["test_kl"], label="Test", linewidth=2, linestyle="--", color="#8e44ad")
    axes[2].set_title("KL Divergence", fontsize=13)
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle("Task 2: VAE Training Progress", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "task2_vae_loss.png"), dpi=150)
    plt.close()
    print("✓ Task 2 VAE loss curves")


def plot_transformer_loss():
    """Plot Task 3 Transformer loss and perplexity."""
    path = os.path.join(OUTPUT_DIR, "task3", "train_history.json")
    if not os.path.exists(path):
        print("No Transformer history found, skipping.")
        return
    
    with open(path) as f:
        h = json.load(f)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(h["train_loss"], label="Train", linewidth=2, color="#3498db")
    ax1.plot(h["test_loss"], label="Test", linewidth=2, linestyle="--", color="#e74c3c")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Training Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(h["train_ppl"], label="Train", linewidth=2, color="#2ecc71")
    ax2.plot(h["test_ppl"], label="Test", linewidth=2, linestyle="--", color="#27ae60")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Perplexity")
    ax2.set_title("Perplexity")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle("Task 3: Music Transformer Training", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "task3_transformer.png"), dpi=150)
    plt.close()
    print("✓ Task 3 Transformer loss/perplexity")


def plot_rlhf_results():
    """Plot Task 4 RLHF before/after comparison."""
    path = os.path.join(OUTPUT_DIR, "task4", "before_after_comparison.json")
    history_path = os.path.join(OUTPUT_DIR, "task4", "rlhf_history.json")
    
    if not os.path.exists(path):
        print("No RLHF results found, skipping.")
        return
    
    with open(path) as f:
        comp = json.load(f)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Before vs After bar chart
    before = comp["before_scores"]
    after = comp["after_scores"]
    x = np.arange(len(before))
    width = 0.35
    
    axes[0].bar(x - width/2, before, width, label="Before RLHF", color="#e74c3c", alpha=0.85)
    axes[0].bar(x + width/2, after, width, label="After RLHF", color="#2ecc71", alpha=0.85)
    axes[0].set_xlabel("Sample")
    axes[0].set_ylabel("Reward Score")
    axes[0].set_title("Before vs After RLHF")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(i+1) for i in x])
    
    # Reward progression (if history exists)
    if os.path.exists(history_path):
        with open(history_path) as f:
            h = json.load(f)
        rewards = h["reward"]
        axes[1].plot(rewards, alpha=0.5, linewidth=1, color="#3498db")
        window = min(20, len(rewards))
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
            axes[1].plot(range(window-1, len(rewards)), smoothed, linewidth=2.5, color="#e74c3c", label="Smoothed")
        axes[1].set_xlabel("RLHF Step")
        axes[1].set_ylabel("Mean Reward")
        axes[1].set_title("Reward During Training")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.suptitle("Task 4: RLHF Music Tuning Results", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "task4_rlhf.png"), dpi=150)
    plt.close()
    print("✓ Task 4 RLHF results")


def plot_all_loss_comparison():
    """Single plot comparing loss curves across tasks."""
    fig, ax = plt.subplots(figsize=(12, 6))
    has_data = False
    
    # AE
    path = os.path.join(OUTPUT_DIR, "task1", "train_history.json")
    if os.path.exists(path):
        with open(path) as f:
            h = json.load(f)
        ax.plot(h["test_loss"], label="Task 1: Autoencoder (MSE)", linewidth=2)
        has_data = True
    
    # VAE
    path = os.path.join(OUTPUT_DIR, "task2", "train_history.json")
    if os.path.exists(path):
        with open(path) as f:
            h = json.load(f)
        ax.plot(h["test_recon"], label="Task 2: VAE (Recon)", linewidth=2)
        has_data = True
    
    # Transformer
    path = os.path.join(OUTPUT_DIR, "task3", "train_history.json")
    if os.path.exists(path):
        with open(path) as f:
            h = json.load(f)
        ax.plot(h["test_loss"], label="Task 3: Transformer (CE)", linewidth=2)
        has_data = True
    
    if has_data:
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)
        ax.set_title("Test Loss Comparison Across Tasks", fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "all_losses_comparison.png"), dpi=150)
        plt.close()
        print("✓ All losses comparison")


if __name__ == "__main__":
    print("Generating all plots...\n")
    plot_ae_loss()
    plot_vae_loss()
    plot_transformer_loss()
    plot_rlhf_results()
    plot_all_loss_comparison()
    print(f"\nAll plots saved to {PLOT_DIR}/")
