# src/evaluation/metrics.py
"""
Evaluation metrics for music generation quality.
Includes: pitch histogram similarity, rhythm diversity, repetition ratio.
"""
import numpy as np


def pitch_histogram(piano_roll, normalize=True):
    """
    Compute 12-bin pitch class histogram from piano roll.
    
    Args:
        piano_roll: np.ndarray (seq_len, 128) — binary or float
        normalize: if True, return probabilities
        
    Returns:
        np.ndarray of shape (12,) — pitch class histogram
    """
    active = (piano_roll > 0).astype(float)
    pitch_counts = active.sum(axis=0)  # (128,)
    
    # Fold into 12 pitch classes (C, C#, D, ... B)
    histogram = np.zeros(12)
    for pitch in range(128):
        pc = pitch % 12
        histogram[pc] += pitch_counts[pitch]
    
    if normalize and histogram.sum() > 0:
        histogram /= histogram.sum()
    
    return histogram


def pitch_histogram_similarity(p, q):
    """
    L1 distance between two pitch histograms.
    H(p, q) = Σ |p_i - q_i|   for i = 1..12
    
    Lower is more similar. Range: [0, 2] for normalized histograms.
    """
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)
    return float(np.sum(np.abs(p - q)))


def rhythm_diversity(piano_roll):
    """
    Rhythm diversity score: ratio of unique note durations to total notes.
    D_rhythm = #unique_durations / #total_notes
    
    Range: [0, 1]. Higher = more diverse rhythm.
    """
    durations = extract_durations(piano_roll)
    if len(durations) == 0:
        return 0.0
    return len(set(durations)) / len(durations)


def extract_durations(piano_roll):
    """Extract note durations from piano roll."""
    durations = []
    binary = (piano_roll > 0).astype(int)
    
    for pitch in range(binary.shape[1]):
        active = False
        start = 0
        for t in range(binary.shape[0]):
            if binary[t, pitch] and not active:
                active = True
                start = t
            elif not binary[t, pitch] and active:
                durations.append(t - start)
                active = False
        if active:
            durations.append(binary.shape[0] - start)
    
    return durations


def repetition_ratio(piano_roll, pattern_length=4):
    """
    Repetition ratio: fraction of repeated patterns.
    R = #repeated_patterns / #total_patterns
    
    Range: [0, 1]. Lower = more diverse.
    """
    binary = (piano_roll > 0).astype(int)
    patterns = []
    
    for i in range(0, binary.shape[0] - pattern_length + 1):
        p = tuple(binary[i:i + pattern_length].flatten().tolist())
        patterns.append(p)
    
    if len(patterns) == 0:
        return 0.0
    
    from collections import Counter
    counts = Counter(patterns)
    repeated = sum(1 for p in patterns if counts[p] > 1)
    return repeated / len(patterns)


def note_density(piano_roll):
    """Compute note density: average active notes per time step."""
    active = (piano_roll > 0).astype(float)
    return float(active.sum(axis=1).mean())


def pitch_range_score(piano_roll):
    """Compute the pitch range used (in semitones)."""
    active = (piano_roll > 0).astype(float)
    pitch_activity = active.sum(axis=0)
    active_pitches = np.where(pitch_activity > 0)[0]
    if len(active_pitches) == 0:
        return 0
    return int(active_pitches[-1] - active_pitches[0])


def compute_all_metrics(piano_roll, reference_roll=None):
    """
    Compute all metrics for a single piano roll.
    
    Returns:
        dict with all metric values
    """
    results = {
        "rhythm_diversity": rhythm_diversity(piano_roll),
        "repetition_ratio": repetition_ratio(piano_roll),
        "note_density": note_density(piano_roll),
        "pitch_range": pitch_range_score(piano_roll),
        "pitch_histogram": pitch_histogram(piano_roll).tolist(),
    }
    
    if reference_roll is not None:
        ref_hist = pitch_histogram(reference_roll)
        gen_hist = pitch_histogram(piano_roll)
        results["pitch_histogram_similarity"] = pitch_histogram_similarity(ref_hist, gen_hist)
    
    return results


def compute_batch_metrics(piano_rolls, reference_rolls=None):
    """
    Compute metrics over a batch of piano rolls.
    Returns mean and std of each metric.
    """
    all_metrics = []
    for i, roll in enumerate(piano_rolls):
        ref = reference_rolls[i % len(reference_rolls)] if reference_rolls is not None else None
        m = compute_all_metrics(roll, ref)
        all_metrics.append(m)
    
    # Aggregate
    keys = ["rhythm_diversity", "repetition_ratio", "note_density", "pitch_range"]
    if reference_rolls is not None:
        keys.append("pitch_histogram_similarity")
    
    summary = {}
    for k in keys:
        values = [m[k] for m in all_metrics]
        summary[k] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
    
    return summary