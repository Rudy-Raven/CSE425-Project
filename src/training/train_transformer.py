# src/training/train_transformer.py
"""
Task 3: Train Transformer for Long-Horizon Music Generation.

Loss:       L_TR = -Σ log p_θ(x_t | x_{<t})
Perplexity: exp(L_TR / T)
"""
import os
import sys
import json
import math
import argparse
import subprocess
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.transformer import MusicTransformer
from src.preprocessing.tokenizer import (
    PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, VOCAB_SIZE,
    tokenize_dataset, midi_to_tokens, save_vocabulary,
)
from src.preprocessing.midi_parser import discover_midi_files
from src.config import (
    DEVICE, LEARNING_RATE,
    TF_D_MODEL, TF_NHEAD, TF_NUM_LAYERS, TF_DIM_FF,
    TF_DROPOUT, TF_MAX_SEQ_LEN, TF_EPOCHS,
    RAW_MIDI_DIR, PROCESSED_DIR, OUTPUT_DIR, TRAIN_SPLIT_DIR,
)

# ─── Paths ──────────────────────────────────────────────────────────
TASK_DIR = os.path.join(OUTPUT_DIR, "task3")
CHECKPOINT_DIR = os.path.join(TASK_DIR, "checkpoints")
PLOT_DIR = os.path.join(TASK_DIR, "plots")
TOKEN_DATA_PATH = os.path.join(PROCESSED_DIR, "tokenized_sequences.npy")
TRAIN_TOKEN_PATH = os.path.join(TRAIN_SPLIT_DIR, "train_tokens.npy")
TEST_TOKEN_PATH = os.path.join(TRAIN_SPLIT_DIR, "test_tokens.npy")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

BATCH_SIZE = 8  # Reduced for fast smoke testing


def bytes_to_mb(value):
    return value / (1024 ** 2)


def log_memory_usage(prefix):
    """Lightweight memory snapshot for debugging bottlenecks."""
    try:
        import resource

        # On macOS ru_maxrss is already in bytes.
        rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"{prefix} | RAM (max RSS): {bytes_to_mb(rss_bytes):.2f} MB")
    except Exception as exc:
        print(f"{prefix} | RAM usage unavailable: {exc}")

    if torch.cuda.is_available():
        allocated = bytes_to_mb(torch.cuda.memory_allocated())
        reserved = bytes_to_mb(torch.cuda.memory_reserved())
        print(f"{prefix} | GPU (CUDA) allocated/reserved: {allocated:.2f}/{reserved:.2f} MB")
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            allocated = bytes_to_mb(torch.mps.current_allocated_memory())
            print(f"{prefix} | GPU (MPS) allocated: {allocated:.2f} MB")
        except Exception as exc:
            print(f"{prefix} | GPU (MPS) usage unavailable: {exc}")


def prepare_tokenized_data(num_files=50, single_file_test=False, force_retokenize=False):
    """Tokenize MIDI files if not already done."""
    if os.path.exists(TOKEN_DATA_PATH) and not force_retokenize:
        print(f"Loading existing tokenized data from {TOKEN_DATA_PATH}")
        return np.load(TOKEN_DATA_PATH)

    print("Tokenizing MIDI files...")
    midi_dir = os.path.join(RAW_MIDI_DIR, "maestro-v3.0.0")
    midi_files = discover_midi_files(midi_dir)
    print(f"Found {len(midi_files)} MIDI files")

    if single_file_test:
        midi_files = midi_files[:1]
        print(f"Single-file tokenization test enabled. Using: {midi_files[0]}")
    else:
        # Use a random subset for faster smoke testing.
        sample_size = min(num_files, len(midi_files))
        rng = np.random.default_rng(42)
        sampled_indices = rng.choice(len(midi_files), size=sample_size, replace=False)
        midi_files = [midi_files[i] for i in sampled_indices]
        print(f"Using random subset of {len(midi_files)} MIDI files for tokenization")

    print("Selected files (tokenization order):")
    for idx, midi_path in enumerate(midi_files, start=1):
        print(f"  [{idx}/{len(midi_files)}] {midi_path}")

    print("Starting tokenization...")

    data = tokenize_dataset(
        midi_files,
        max_length=TF_MAX_SEQ_LEN,
        save_path=TOKEN_DATA_PATH,
        verbose=True,
    )
    print(f"Tokenization finished. Dataset shape: {data.shape}")

    # Also save vocabulary
    save_vocabulary(os.path.join(PROCESSED_DIR, "vocabulary.json"))

    return data


def load_data(num_files=50, single_file_test=False, force_retokenize=False):
    """Load tokenized train/test data."""
    if os.path.exists(TRAIN_TOKEN_PATH) and os.path.exists(TEST_TOKEN_PATH) and not force_retokenize:
        train_data = np.load(TRAIN_TOKEN_PATH)
        test_data = np.load(TEST_TOKEN_PATH)
    else:
        data = prepare_tokenized_data(
            num_files=num_files,
            single_file_test=single_file_test,
            force_retokenize=force_retokenize,
        )
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(data))
        split = int(len(data) * 0.8)
        train_data = data[indices[:split]]
        test_data = data[indices[split:]]

        os.makedirs(TRAIN_SPLIT_DIR, exist_ok=True)
        np.save(TRAIN_TOKEN_PATH, train_data)
        np.save(TEST_TOKEN_PATH, test_data)

    print(f"Train: {train_data.shape}, Test: {test_data.shape}")
    return train_data, test_data


def save_training_plots(history):
    """Import matplotlib lazily to avoid startup stalls."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Train Loss", linewidth=2)
    ax1.plot(history["test_loss"], label="Test Loss", linewidth=2, linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Transformer Training Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_ppl"], label="Train PPL", linewidth=2, color="green")
    ax2.plot(history["test_ppl"], label="Test PPL", linewidth=2, linestyle="--", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Perplexity")
    ax2.set_title("Transformer Perplexity")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Task 3: Music Transformer — Training Progress", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "transformer_training.png"), dpi=150)
    plt.close()
    print(f"Training plots saved to {PLOT_DIR}/")


def train(no_plot=False, num_files=50, single_file_test=False, force_retokenize=False):
    if DEVICE.type not in {"cuda", "mps"}:
        raise RuntimeError(
            "GPU is required for Transformer training, but current device is "
            f"'{DEVICE.type}'. Ensure CUDA/MPS is available, or run from an "
            "environment where GPU is exposed."
        )
    print(f"Device: {DEVICE}")


    train_data, test_data = load_data(
        num_files=num_files,
        single_file_test=single_file_test,
        force_retokenize=force_retokenize,
    )

    train_tensor = torch.tensor(train_data, dtype=torch.long)
    test_tensor = torch.tensor(test_data, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_tensor), batch_size=BATCH_SIZE, shuffle=False)

    model = MusicTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=TF_D_MODEL,
        nhead=TF_NHEAD,
        num_layers=TF_NUM_LAYERS,
        dim_feedforward=TF_DIM_FF,
        dropout=TF_DROPOUT,
        max_seq_len=TF_MAX_SEQ_LEN,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    # Cosine annealing with warmup
    warmup_epochs = 3
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(TF_EPOCHS - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)

    history = {"train_loss": [], "test_loss": [], "train_ppl": [], "test_ppl": []}

    print(f"\nTraining MusicTransformer for {TF_EPOCHS} epochs...")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(TF_EPOCHS):
        print(f"Epoch {epoch + 1}/{TF_EPOCHS} starting...")
        log_memory_usage(prefix=f"[Epoch {epoch + 1}] pre-train")
        # ── Train ──
        model.train()
        total_loss, n_tokens = 0, 0

        total_steps = len(train_loader)
        for step_idx, (x,) in enumerate(
            tqdm(train_loader, desc=f"Epoch {epoch+1}/{TF_EPOCHS}", leave=False), start=1
        ):
            if step_idx == 1 or step_idx % 50 == 0 or step_idx == total_steps:
                print(f"Epoch {epoch + 1}/{TF_EPOCHS} | Step {step_idx}/{total_steps}")
            x = x.to(DEVICE)
            # Input: all tokens except last; Target: all tokens except first
            input_tokens = x[:, :-1]
            target_tokens = x[:, 1:]

            pad_mask = (input_tokens == PAD_TOKEN)

            logits = model(input_tokens, pad_mask=pad_mask)

            # Flatten for cross-entropy
            B, T, V = logits.shape
            loss = criterion(logits.reshape(-1, V), target_tokens.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Count non-pad tokens
            mask = (target_tokens != PAD_TOKEN)
            total_loss += loss.item() * mask.sum().item()
            n_tokens += mask.sum().item()

        train_loss = total_loss / max(n_tokens, 1)
        train_ppl = math.exp(min(train_loss, 100))  # cap to avoid overflow

        # ── Evaluate ──
        model.eval()
        total_loss, n_tokens = 0, 0

        with torch.no_grad():
            for (x,) in test_loader:
                x = x.to(DEVICE)
                input_tokens = x[:, :-1]
                target_tokens = x[:, 1:]
                pad_mask = (input_tokens == PAD_TOKEN)

                logits = model(input_tokens, pad_mask=pad_mask)
                B, T, V = logits.shape
                loss = criterion(logits.reshape(-1, V), target_tokens.reshape(-1))

                mask = (target_tokens != PAD_TOKEN)
                total_loss += loss.item() * mask.sum().item()
                n_tokens += mask.sum().item()

        test_loss = total_loss / max(n_tokens, 1)
        test_ppl = math.exp(min(test_loss, 100))

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_ppl"].append(train_ppl)
        history["test_ppl"].append(test_ppl)

        scheduler.step()

        if (epoch + 1) % 2 == 0 or epoch == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch+1}/{TF_EPOCHS} | "
                f"Train Loss: {train_loss:.4f} PPL: {train_ppl:.2f} | "
                f"Test Loss: {test_loss:.4f} PPL: {test_ppl:.2f} | "
                f"LR: {lr:.6f}"
            )
        log_memory_usage(prefix=f"[Epoch {epoch + 1}] post-eval")

    # ── Save ──
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "transformer.pth"))
    print(f"\nModel saved to {CHECKPOINT_DIR}/transformer.pth")

    with open(os.path.join(TASK_DIR, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    if no_plot:
        print("Skipping plot generation (--no-plot).")
    else:
        save_training_plots(history)

    return model, history


def run_bottleneck():
    """
    Launch torch bottleneck profiler on this module without recursion.
    """
    cmd = [
        sys.executable,
        "-m",
        "torch.utils.bottleneck",
        "-m",
        "src.training.train_transformer",
        "--skip-profile",
    ]
    print("Running bottleneck profiler:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MusicTransformer")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Run via torch.utils.bottleneck to profile performance.",
    )
    parser.add_argument(
        "--skip-profile",
        action="store_true",
        help="Internal flag to avoid recursive bottleneck invocation.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip matplotlib plotting after training.",
    )
    parser.add_argument(
        "--tokenize-files",
        type=int,
        default=50,
        help="Number of random MIDI files to tokenize for training data.",
    )
    parser.add_argument(
        "--single-file-test",
        action="store_true",
        help="Tokenize exactly one MIDI file for quick tokenization testing.",
    )
    parser.add_argument(
        "--retokenize",
        action="store_true",
        help="Force rebuilding tokenized/train-test token arrays from selected files.",
    )
    args = parser.parse_args()

    if args.profile and not args.skip_profile:
        run_bottleneck()
    else:
        train(
            no_plot=args.no_plot,
            num_files=args.tokenize_files,
            single_file_test=args.single_file_test,
            force_retokenize=args.retokenize,
        )
