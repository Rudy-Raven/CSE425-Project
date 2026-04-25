# src/generation/generate_transformer_music.py
"""
Task 3: Generate music from trained Transformer.
Generates 10 long-sequence compositions using autoregressive sampling.
"""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.transformer import MusicTransformer
from src.preprocessing.tokenizer import (
    BOS_TOKEN, EOS_TOKEN, VOCAB_SIZE, tokens_to_midi,
)
from src.generation.midi_export import validate_midi
from src.config import (
    DEVICE, OUTPUT_DIR,
    TF_D_MODEL, TF_NHEAD, TF_NUM_LAYERS, TF_DIM_FF,
    TF_DROPOUT, TF_MAX_SEQ_LEN,
    GEN_TEMPERATURE, GEN_TOP_K,
)

TASK_DIR = os.path.join(OUTPUT_DIR, "task3")
SAMPLE_DIR = os.path.join(TASK_DIR, "samples")
CHECKPOINT = os.path.join(TASK_DIR, "checkpoints", "transformer.pth")

NUM_SAMPLES = 10


def load_model():
    model = MusicTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=TF_D_MODEL,
        nhead=TF_NHEAD,
        num_layers=TF_NUM_LAYERS,
        dim_feedforward=TF_DIM_FF,
        dropout=TF_DROPOUT,
        max_seq_len=TF_MAX_SEQ_LEN,
    ).to(DEVICE)

    if os.path.exists(CHECKPOINT):
        model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
        print(f"Loaded Transformer from {CHECKPOINT}")
    else:
        print("WARNING: No checkpoint found, using random model")

    model.eval()
    return model


def generate():
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    model = load_model()

    temperatures = [0.8, 0.9, 1.0, 1.0, 1.1, 1.1, 1.2, 0.8, 0.9, 1.0]

    print(f"\nGenerating {NUM_SAMPLES} Transformer compositions...")
    for i in range(NUM_SAMPLES):
        temp = temperatures[i] if i < len(temperatures) else GEN_TEMPERATURE
        start_tokens = [BOS_TOKEN]

        tokens = model.generate(
            start_tokens,
            max_length=TF_MAX_SEQ_LEN,
            temperature=temp,
            top_k=GEN_TOP_K,
        )

        filename = os.path.join(SAMPLE_DIR, f"transformer_{i+1}.mid")
        tokens_to_midi(tokens, output_path=filename)

        info = validate_midi(filename)
        print(
            f"  [{i+1}/{NUM_SAMPLES}] temp={temp:.1f} | "
            f"{len(tokens)} tokens | "
            f"{info['notes']} notes, {info['duration']:.1f}s → {filename}"
        )

    print("Transformer generation complete!")


if __name__ == "__main__":
    generate()
