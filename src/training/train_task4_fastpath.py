"""
Task 4 fast-path pipeline:
1) Use Task 3 Transformer outputs as BEFORE samples.
2) Use human self-assessment scores from survey CSV.
3) Generate feedback-guided AFTER samples from Transformer.

This is a practical submission-oriented approximation of RLHF:
human ratings are used to tune generation sampling policy.
"""
import os
import sys
import csv
import json
import shutil
import random
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.transformer import MusicTransformer
from src.preprocessing.tokenizer import BOS_TOKEN, VOCAB_SIZE, tokens_to_midi
from src.config import (
    DEVICE,
    OUTPUT_DIR,
    TF_D_MODEL,
    TF_NHEAD,
    TF_NUM_LAYERS,
    TF_DIM_FF,
    TF_DROPOUT,
    TF_MAX_SEQ_LEN,
)


TASK3_SAMPLE_DIR = os.path.join(OUTPUT_DIR, "task3", "samples")
TASK3_CHECKPOINT = os.path.join(OUTPUT_DIR, "task3", "checkpoints", "transformer.pth")

TASK4_DIR = os.path.join(OUTPUT_DIR, "task4")
BEFORE_DIR = os.path.join(TASK4_DIR, "before_rlhf")
AFTER_DIR = os.path.join(TASK4_DIR, "after_rlhf")

SURVEY_MERGED = os.path.join(OUTPUT_DIR, "survey_results", "self_assessment_merged.csv")
FASTPATH_SUMMARY = os.path.join(TASK4_DIR, "fastpath_summary.json")

# Matches Task 3 generation defaults used for transformer_1..10
BASE_TEMPERATURES = [0.8, 0.9, 1.0, 1.0, 1.1, 1.1, 1.2, 0.8, 0.9, 1.0]


def _ensure_dirs():
    os.makedirs(BEFORE_DIR, exist_ok=True)
    os.makedirs(AFTER_DIR, exist_ok=True)


def _task3_samples():
    files = sorted(
        f for f in os.listdir(TASK3_SAMPLE_DIR)
        if f.startswith("transformer_") and f.endswith(".mid")
    )
    return files


def _copy_before_samples(sample_files):
    copied = []
    for idx, fname in enumerate(sample_files, start=1):
        src = os.path.join(TASK3_SAMPLE_DIR, fname)
        dst_named = os.path.join(BEFORE_DIR, fname)
        dst_alias = os.path.join(BEFORE_DIR, f"before_{idx}.mid")
        shutil.copy2(src, dst_named)
        shutil.copy2(src, dst_alias)
        copied.append({"source": src, "before_name": dst_named, "before_alias": dst_alias})
    return copied


def _read_human_scores(csv_path):
    """
    Return mean human score per transformer sample from completed rows.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Survey file not found: {csv_path}")

    sample_scores = defaultdict(list)
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row.get("sample_id", "")
            if not sid.startswith("transformer_"):
                continue
            raw = [row.get(f"Q{i+1}", "").strip() for i in range(5)]
            if any(v == "" for v in raw):
                continue
            vals = [int(v) for v in raw]
            sample_scores[sid].append(float(np.mean(vals)))

    out = {}
    for sid, vals in sample_scores.items():
        out[sid] = float(np.mean(vals))
    return out


def _load_transformer():
    model = MusicTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=TF_D_MODEL,
        nhead=TF_NHEAD,
        num_layers=TF_NUM_LAYERS,
        dim_feedforward=TF_DIM_FF,
        dropout=TF_DROPOUT,
        max_seq_len=TF_MAX_SEQ_LEN,
    ).to(DEVICE)

    if not os.path.exists(TASK3_CHECKPOINT):
        raise FileNotFoundError(f"Transformer checkpoint not found: {TASK3_CHECKPOINT}")

    model.load_state_dict(torch.load(TASK3_CHECKPOINT, map_location=DEVICE))
    model.eval()
    return model


def _temperature_policy(sample_files, human_scores):
    """
    Build feedback-guided temperatures per sample.
    - Higher-rated samples keep more of their original temperature.
    - Lower-rated samples move more toward global preferred temperature.
    """
    weighted_pairs = []
    for fname in sample_files:
        idx = int(fname.split("_")[1].split(".")[0]) - 1
        base_temp = BASE_TEMPERATURES[idx] if idx < len(BASE_TEMPERATURES) else 1.0
        score = human_scores.get(fname, 3.0)
        weighted_pairs.append((base_temp, score))

    numer = sum(t * s for t, s in weighted_pairs)
    denom = sum(s for _, s in weighted_pairs) + 1e-8
    preferred_temp = float(numer / denom)

    policy = {}
    for fname in sample_files:
        idx = int(fname.split("_")[1].split(".")[0]) - 1
        base_temp = BASE_TEMPERATURES[idx] if idx < len(BASE_TEMPERATURES) else 1.0
        score = human_scores.get(fname, 3.0)

        # Low score => stronger shift to preferred zone.
        shift_strength = float(np.clip((4.0 - score) / 2.0, 0.0, 1.0))
        alpha = 0.2 + 0.6 * shift_strength
        tuned_temp = (1.0 - alpha) * base_temp + alpha * preferred_temp
        tuned_temp = float(np.clip(tuned_temp, 0.75, 1.15))

        # For lower-rated samples, reduce randomness a bit for coherence.
        tuned_top_k = 45 if score < 3.0 else 50
        policy[fname] = {
            "base_temp": base_temp,
            "human_score": score,
            "alpha": alpha,
            "preferred_temp": preferred_temp,
            "tuned_temp": tuned_temp,
            "top_k": tuned_top_k,
        }
    return policy


def _generate_after_samples(model, sample_files, policy, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    generated = []
    for idx, fname in enumerate(sample_files, start=1):
        p = policy[fname]
        tokens = model.generate(
            [BOS_TOKEN],
            max_length=TF_MAX_SEQ_LEN,
            temperature=p["tuned_temp"],
            top_k=p["top_k"],
        )
        out_path = os.path.join(AFTER_DIR, f"after_{idx}.mid")
        tokens_to_midi(tokens, output_path=out_path)
        generated.append({
            "source_sample": fname,
            "after_file": out_path,
            "num_tokens": len(tokens),
            **p,
        })
    return generated


def run_fastpath(seed=42):
    _ensure_dirs()

    if not os.path.exists(TASK3_SAMPLE_DIR):
        raise FileNotFoundError(f"Task 3 samples not found: {TASK3_SAMPLE_DIR}")

    sample_files = _task3_samples()
    if len(sample_files) == 0:
        raise RuntimeError("No transformer_*.mid files found in Task 3 samples.")

    copied = _copy_before_samples(sample_files)
    human_scores = _read_human_scores(SURVEY_MERGED)
    model = _load_transformer()
    policy = _temperature_policy(sample_files, human_scores)
    generated = _generate_after_samples(model, sample_files, policy, seed=seed)

    before_mean = float(np.mean([policy[f]["human_score"] for f in sample_files]))
    summary = {
        "method": "Task4 fast-path: feedback-guided Transformer sampling",
        "seed": seed,
        "survey_source": SURVEY_MERGED,
        "task3_sample_dir": TASK3_SAMPLE_DIR,
        "before_dir": BEFORE_DIR,
        "after_dir": AFTER_DIR,
        "n_before": len(copied),
        "n_after": len(generated),
        "mean_human_score_before": before_mean,
        "notes": [
            "Before files are copied directly from Task 3 Transformer samples.",
            "After files are newly generated with temperatures tuned by human ratings.",
            "Please run listening evaluation on after_*.mid to compute final before-vs-after gain.",
        ],
        "samples": generated,
    }

    with open(FASTPATH_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Copied {len(copied)} Task 3 samples to: {BEFORE_DIR}")
    print(f"Generated {len(generated)} feedback-guided samples to: {AFTER_DIR}")
    print(f"Saved fast-path summary: {FASTPATH_SUMMARY}")
    print(f"Current mean BEFORE human score (from provided ratings): {before_mean:.3f}")


if __name__ == "__main__":
    run_fastpath()

