# src/training/train_rlhf.py
"""
Task 4: Reinforcement Learning for Human Preference Music Tuning (RLHF).

Objective:   max_θ E[r(X_gen)]
Policy Gradient: ∇_θ J(θ) = E[r ∇_θ log p_θ(X)]

Uses the VAE as the generator policy and optimizes it using REINFORCE
with a proxy reward function (or trained neural reward model).
"""
import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.vae import MusicVAE
from src.models.reward_model import ProxyRewardFunction, NeuralRewardModel
from src.generation.midi_export import piano_roll_to_midi
from src.config import (
    DEVICE, NUM_PITCHES, OUTPUT_DIR,
    VAE_HIDDEN_SIZE, VAE_LATENT_DIM, VAE_NUM_LAYERS,
    RLHF_LR, RLHF_STEPS, RLHF_BATCH_SIZE, SEQ_LENGTH,
)

# ─── Paths ──────────────────────────────────────────────────────────
TASK_DIR = os.path.join(OUTPUT_DIR, "task4")
CHECKPOINT_DIR = os.path.join(TASK_DIR, "checkpoints")
PLOT_DIR = os.path.join(TASK_DIR, "plots")
SAMPLE_DIR = os.path.join(TASK_DIR, "samples")
BEFORE_DIR = os.path.join(TASK_DIR, "before_rlhf")
AFTER_DIR = os.path.join(TASK_DIR, "after_rlhf")

for d in [CHECKPOINT_DIR, PLOT_DIR, SAMPLE_DIR, BEFORE_DIR, AFTER_DIR]:
    os.makedirs(d, exist_ok=True)

# Path to pretrained VAE
VAE_CHECKPOINT = os.path.join(OUTPUT_DIR, "task2", "checkpoints", "vae.pth")


def load_pretrained_vae():
    """Load pretrained VAE from Task 2."""
    model = MusicVAE(
        input_size=NUM_PITCHES,
        hidden_size=VAE_HIDDEN_SIZE,
        latent_size=VAE_LATENT_DIM,
        num_layers=VAE_NUM_LAYERS,
    ).to(DEVICE)

    if os.path.exists(VAE_CHECKPOINT):
        model.load_state_dict(torch.load(VAE_CHECKPOINT, map_location=DEVICE))
        print(f"Loaded pretrained VAE from {VAE_CHECKPOINT}")
    else:
        print("WARNING: No pretrained VAE found. Using random initialization.")

    return model


def generate_samples(model, num_samples, seq_len=SEQ_LENGTH):
    """Generate samples from the VAE by sampling z ~ N(0, I)."""
    model.eval()
    z = torch.randn(num_samples, VAE_LATENT_DIM).to(DEVICE)
    with torch.no_grad():
        output = model.decode(z, seq_len)
        output = torch.sigmoid(output)
    return output


def train_rlhf():
    """
    RLHF training loop using REINFORCE policy gradient.
    
    The VAE decoder is the policy: π_θ(X|z)
    We optimize: max E[r(X_gen)]
    Using: ∇_θ J(θ) = E[r · ∇_θ log π_θ(X)]
    """
    print(f"Device: {DEVICE}")
    print(f"RLHF Steps: {RLHF_STEPS}, Batch: {RLHF_BATCH_SIZE}, LR: {RLHF_LR}")

    model = load_pretrained_vae()
    reward_fn = ProxyRewardFunction()

    # ── Generate "before" samples ──
    print("\nGenerating pre-RLHF samples...")
    before_samples = generate_samples(model, 10)
    before_rolls = (before_samples.cpu().numpy() > 0.3).astype(np.float32)
    before_scores = reward_fn.batch_score(before_rolls)
    
    for i in range(10):
        piano_roll_to_midi(before_rolls[i], os.path.join(BEFORE_DIR, f"before_{i+1}.mid"))
    print(f"Pre-RLHF mean reward: {before_scores.mean():.3f}")

    # ── RLHF Training ──
    optimizer = torch.optim.Adam(model.parameters(), lr=RLHF_LR)
    
    history = {"reward": [], "loss": []}
    baseline_reward = before_scores.mean()  # reward baseline for variance reduction

    print(f"\nStarting RLHF training...")
    for step in range(RLHF_STEPS):
        model.train()
        
        # Sample latent vectors
        z = torch.randn(RLHF_BATCH_SIZE, VAE_LATENT_DIM).to(DEVICE)
        
        # Generate music (with gradients)
        raw_output = model.decode(z, SEQ_LENGTH)
        output = torch.sigmoid(raw_output)
        
        # Compute rewards (no grad needed for reward)
        with torch.no_grad():
            piano_rolls = (output.cpu().numpy() > 0.3).astype(np.float32)
            rewards = reward_fn.batch_score(piano_rolls)
            rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(DEVICE)
        
        # REINFORCE: approximate ∇_θ J(θ) = E[r · ∇_θ log p(X)]
        # We use the reconstruction probability as log p(X)
        # Advantage = reward - baseline (variance reduction)
        advantage = rewards_tensor - baseline_reward
        
        # Binary cross-entropy as negative log-likelihood proxy
        log_prob = -F.binary_cross_entropy_with_logits(
            raw_output, 
            (output > 0.3).float().detach(),
            reduction='none'
        ).sum(dim=(1, 2))
        
        # Policy gradient loss: -E[advantage * log_prob]
        policy_loss = -(advantage * log_prob).mean()
        
        optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        
        # Update baseline (exponential moving average)
        baseline_reward = 0.95 * baseline_reward + 0.05 * rewards.mean()
        
        history["reward"].append(float(rewards.mean()))
        history["loss"].append(float(policy_loss.item()))
        
        if (step + 1) % 20 == 0 or step == 0:
            print(
                f"Step {step+1}/{RLHF_STEPS} | "
                f"Mean Reward: {rewards.mean():.3f} | "
                f"Policy Loss: {policy_loss.item():.4f}"
            )

    # ── Generate "after" samples ──
    print("\nGenerating post-RLHF samples...")
    after_samples = generate_samples(model, 10)
    after_rolls = (after_samples.cpu().numpy() > 0.3).astype(np.float32)
    after_scores = reward_fn.batch_score(after_rolls)

    for i in range(10):
        piano_roll_to_midi(after_rolls[i], os.path.join(AFTER_DIR, f"after_{i+1}.mid"))
    print(f"Post-RLHF mean reward: {after_scores.mean():.3f}")

    # ── Save ──
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "vae_rlhf.pth"))

    with open(os.path.join(TASK_DIR, "rlhf_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Before/After comparison ──
    comparison = {
        "before_mean_reward": float(before_scores.mean()),
        "before_std_reward": float(before_scores.std()),
        "after_mean_reward": float(after_scores.mean()),
        "after_std_reward": float(after_scores.std()),
        "improvement": float(after_scores.mean() - before_scores.mean()),
        "before_scores": before_scores.tolist(),
        "after_scores": after_scores.tolist(),
    }
    with open(os.path.join(TASK_DIR, "before_after_comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\n{'='*50}")
    print(f"RLHF Results:")
    print(f"  Before: {before_scores.mean():.3f} ± {before_scores.std():.3f}")
    print(f"  After:  {after_scores.mean():.3f} ± {after_scores.std():.3f}")
    print(f"  Improvement: {comparison['improvement']:+.3f}")
    print(f"{'='*50}")

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Reward over training
    axes[0].plot(history["reward"], linewidth=1.5, alpha=0.7)
    # Smoothed
    window = min(20, len(history["reward"]))
    if window > 1:
        smoothed = np.convolve(history["reward"], np.ones(window)/window, mode="valid")
        axes[0].plot(range(window-1, len(history["reward"])), smoothed, linewidth=2.5, color="red", label="Smoothed")
    axes[0].set_xlabel("RLHF Step")
    axes[0].set_ylabel("Mean Reward")
    axes[0].set_title("Reward During RLHF Training")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Before vs After bar chart
    x_pos = np.arange(10)
    width = 0.35
    axes[1].bar(x_pos - width/2, before_scores, width, label="Before RLHF", color="#e74c3c", alpha=0.8)
    axes[1].bar(x_pos + width/2, after_scores, width, label="After RLHF", color="#2ecc71", alpha=0.8)
    axes[1].set_xlabel("Sample")
    axes[1].set_ylabel("Reward Score")
    axes[1].set_title("Before vs After RLHF")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")

    # Policy loss
    axes[2].plot(history["loss"], linewidth=1.5, alpha=0.7, color="purple")
    axes[2].set_xlabel("RLHF Step")
    axes[2].set_ylabel("Policy Loss")
    axes[2].set_title("Policy Gradient Loss")
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Task 4: RLHF Music Tuning", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "rlhf_results.png"), dpi=150)
    plt.close()
    print(f"Plots saved to {PLOT_DIR}/")

    return model, comparison


if __name__ == "__main__":
    train_rlhf()
