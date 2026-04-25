# src/evaluation/evaluate_all.py
"""
Master evaluation script — runs all metrics on all models.
Generates comparison table matching the spec (Table 3).
"""
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.evaluation.pitch_histogram import histogram_from_midi, analyze_directory, plot_histogram_comparison
from src.evaluation.rhythm_score import rhythm_from_midi, analyze_rhythm_directory
from src.evaluation.metrics import compute_all_metrics
from src.config import OUTPUT_DIR, PROCESSED_DIR

# ─── Model directories ─────────────────────────────────────────────
MODELS = {
    "Random Generator": os.path.join(OUTPUT_DIR, "baselines", "random"),
    "Markov Chain": os.path.join(OUTPUT_DIR, "baselines", "markov"),
    "Task 1: Autoencoder": os.path.join(OUTPUT_DIR, "task1", "samples"),
    "Task 2: VAE": os.path.join(OUTPUT_DIR, "task2", "samples"),
    "Task 3: Transformer": os.path.join(OUTPUT_DIR, "task3", "samples"),
    "Task 4: RLHF-Tuned": os.path.join(OUTPUT_DIR, "task4", "after_rlhf"),
}

PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


def evaluate_model(sample_dir, model_name):
    """Evaluate all MIDI samples in a directory."""
    if not os.path.exists(sample_dir):
        print(f"  ⚠ Directory not found: {sample_dir}")
        return None
    
    midi_files = [f for f in os.listdir(sample_dir) if f.endswith((".mid", ".midi"))]
    if not midi_files:
        print(f"  ⚠ No MIDI files in {sample_dir}")
        return None
    
    print(f"\n  Evaluating {model_name} ({len(midi_files)} samples)...")
    
    # Pitch histogram
    hist = analyze_directory(sample_dir, model_name)
    
    # Rhythm metrics
    rhythm = analyze_rhythm_directory(sample_dir)
    
    # Per-file metrics
    all_rhythm_div = []
    all_rep_ratio = []
    
    for f in midi_files:
        r = rhythm_from_midi(os.path.join(sample_dir, f))
        all_rhythm_div.append(r["diversity"])
    
    result = {
        "model": model_name,
        "num_samples": len(midi_files),
        "pitch_histogram": hist.tolist(),
        "rhythm_diversity": rhythm.get("diversity", {}).get("mean", 0),
        "rhythm_regularity": rhythm.get("regularity", {}).get("mean", 0),
        "mean_notes": rhythm.get("num_notes", {}).get("mean", 0),
    }
    
    return result


def load_training_losses():
    """Load training losses/perplexity from history files."""
    losses = {}
    
    # Task 1
    path = os.path.join(OUTPUT_DIR, "task1", "train_history.json")
    if os.path.exists(path):
        with open(path) as f:
            h = json.load(f)
        losses["Task 1: Autoencoder"] = {"loss": h["test_loss"][-1] if h["test_loss"] else None}
    
    # Task 2
    path = os.path.join(OUTPUT_DIR, "task2", "train_history.json")
    if os.path.exists(path):
        with open(path) as f:
            h = json.load(f)
        losses["Task 2: VAE"] = {"loss": h["test_total"][-1] if h["test_total"] else None}
    
    # Task 3
    path = os.path.join(OUTPUT_DIR, "task3", "train_history.json")
    if os.path.exists(path):
        with open(path) as f:
            h = json.load(f)
        losses["Task 3: Transformer"] = {
            "loss": h["test_loss"][-1] if h["test_loss"] else None,
            "perplexity": h["test_ppl"][-1] if h["test_ppl"] else None,
        }
    
    return losses


def generate_comparison_table():
    """Generate the performance comparison table (Table 3)."""
    print("=" * 70)
    print("PERFORMANCE COMPARISON TABLE")
    print("=" * 70)
    
    results = {}
    for name, path in MODELS.items():
        r = evaluate_model(path, name)
        if r is not None:
            results[name] = r
    
    losses = load_training_losses()
    
    # Header
    header = f"{'Model':<25} {'Loss':>8} {'PPL':>8} {'Rhythm Div':>12} {'Notes':>8} {'Genre':>10}"
    print("\n" + header)
    print("-" * len(header))
    
    genre_control = {
        "Random Generator": "None",
        "Markov Chain": "Weak",
        "Task 1: Autoencoder": "Single",
        "Task 2: VAE": "Moderate",
        "Task 3: Transformer": "Strong",
        "Task 4: RLHF-Tuned": "Strongest",
    }
    
    table_data = []
    for name in MODELS:
        if name not in results:
            continue
        r = results[name]
        loss_info = losses.get(name, {})
        
        loss_str = f"{loss_info.get('loss', 0):.4f}" if loss_info.get("loss") else "–"
        ppl_str = f"{loss_info.get('perplexity', 0):.1f}" if loss_info.get("perplexity") else "–"
        rd = f"{r['rhythm_diversity']:.3f}"
        notes = f"{r['mean_notes']:.0f}"
        genre = genre_control.get(name, "–")
        
        print(f"{name:<25} {loss_str:>8} {ppl_str:>8} {rd:>12} {notes:>8} {genre:>10}")
        
        table_data.append({
            "model": name,
            "loss": loss_info.get("loss"),
            "perplexity": loss_info.get("perplexity"),
            "rhythm_diversity": r["rhythm_diversity"],
            "mean_notes": r["mean_notes"],
            "genre_control": genre,
        })
    
    # Save results
    output_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    with open(output_path, "w") as f:
        json.dump({"results": results, "table": table_data}, f, indent=2)
    print(f"\nResults saved to {output_path}")
    
    return results, table_data


def generate_comparison_plots(results):
    """Generate comparison bar charts."""
    if not results:
        return
    
    models = list(results.keys())
    
    # Rhythm diversity comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    rd_values = [results[m]["rhythm_diversity"] for m in models]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
    
    axes[0].barh(models, rd_values, color=colors, edgecolor="white", height=0.6)
    axes[0].set_xlabel("Rhythm Diversity Score", fontsize=12)
    axes[0].set_title("Rhythm Diversity Comparison", fontsize=13)
    axes[0].grid(True, alpha=0.3, axis="x")
    
    # Mean notes comparison
    notes_values = [results[m]["mean_notes"] for m in models]
    axes[1].barh(models, notes_values, color=colors, edgecolor="white", height=0.6)
    axes[1].set_xlabel("Mean Notes per Sample", fontsize=12)
    axes[1].set_title("Note Density Comparison", fontsize=13)
    axes[1].grid(True, alpha=0.3, axis="x")
    
    plt.suptitle("Model Performance Comparison", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "model_comparison.png"), dpi=150)
    plt.close()
    
    # Pitch histogram comparison
    histograms = [np.array(results[m]["pitch_histogram"]) for m in models if results[m]["pitch_histogram"]]
    labels = [m for m in models if results[m]["pitch_histogram"]]
    
    if histograms:
        plot_histogram_comparison(
            histograms, labels,
            title="Pitch Class Distribution — All Models",
            save_path=os.path.join(PLOT_DIR, "pitch_histograms.png"),
        )
    
    print(f"Comparison plots saved to {PLOT_DIR}/")


if __name__ == "__main__":
    results, table_data = generate_comparison_table()
    generate_comparison_plots(results)
    print("\nEvaluation complete!")
