# src/evaluation/pitch_histogram.py
"""
Pitch histogram analysis and visualization.
Computes 12-bin pitch class histograms and comparison plots.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pretty_midi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.evaluation.metrics import pitch_histogram, pitch_histogram_similarity


PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def histogram_from_midi(midi_path):
    """Compute pitch class histogram from a MIDI file."""
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return np.zeros(12)
    
    counts = np.zeros(12)
    for inst in pm.instruments:
        if not inst.is_drum:
            for note in inst.notes:
                pc = note.pitch % 12
                duration = note.end - note.start
                counts[pc] += duration  # weight by duration
    
    total = counts.sum()
    if total > 0:
        counts /= total
    return counts


def plot_histogram_comparison(histograms, labels, title="Pitch Class Histogram Comparison",
                               save_path=None):
    """
    Plot multiple pitch class histograms side by side.
    
    Args:
        histograms: list of np.ndarray (12,)
        labels: list of str
        title: plot title
        save_path: optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(12)
    width = 0.8 / len(histograms)
    colors = plt.cm.Set2(np.linspace(0, 1, len(histograms)))
    
    for i, (hist, label) in enumerate(zip(histograms, labels)):
        offset = (i - len(histograms) / 2 + 0.5) * width
        ax.bar(x + offset, hist, width, label=label, color=colors[i], alpha=0.85, edgecolor="white")
    
    ax.set_xticks(x)
    ax.set_xticklabels(PITCH_CLASSES, fontsize=11)
    ax.set_xlabel("Pitch Class", fontsize=12)
    ax.set_ylabel("Proportion", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def analyze_directory(midi_dir, label="Generated"):
    """Compute average pitch histogram for all MIDI files in a directory."""
    midi_files = [f for f in os.listdir(midi_dir) if f.endswith((".mid", ".midi"))]
    
    if not midi_files:
        print(f"No MIDI files found in {midi_dir}")
        return np.zeros(12)
    
    histograms = []
    for f in midi_files:
        h = histogram_from_midi(os.path.join(midi_dir, f))
        histograms.append(h)
    
    avg_hist = np.mean(histograms, axis=0)
    print(f"{label}: {len(midi_files)} files, avg histogram computed")
    return avg_hist
