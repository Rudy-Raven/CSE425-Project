# src/evaluation/rhythm_score.py
"""
Rhythm analysis and scoring for generated music.
"""
import os
import sys
import numpy as np
import pretty_midi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.evaluation.metrics import rhythm_diversity, extract_durations, repetition_ratio


def rhythm_from_midi(midi_path, time_resolution=0.125):
    """
    Extract rhythm features from a MIDI file.
    
    Returns:
        dict with rhythm metrics
    """
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return {"diversity": 0, "regularity": 0, "num_notes": 0}
    
    all_notes = []
    for inst in pm.instruments:
        if not inst.is_drum:
            all_notes.extend(inst.notes)
    
    if len(all_notes) == 0:
        return {"diversity": 0, "regularity": 0, "num_notes": 0}
    
    # Quantize durations
    durations = []
    for note in all_notes:
        dur = round((note.end - note.start) / time_resolution) * time_resolution
        durations.append(dur)
    
    # Inter-onset intervals
    onsets = sorted([n.start for n in all_notes])
    if len(onsets) > 1:
        iois = [onsets[i+1] - onsets[i] for i in range(len(onsets)-1)]
        iois = [x for x in iois if x > 0]
        if iois:
            regularity = 1.0 - min(np.std(iois) / (np.mean(iois) + 1e-8), 1.0)
        else:
            regularity = 0.0
    else:
        regularity = 0.0
    
    unique_durations = len(set(durations))
    diversity = unique_durations / len(durations)
    
    return {
        "diversity": float(diversity),
        "regularity": float(regularity),
        "num_notes": len(all_notes),
        "unique_durations": unique_durations,
        "total_notes": len(durations),
        "mean_duration": float(np.mean(durations)),
        "std_duration": float(np.std(durations)),
    }


def analyze_rhythm_directory(midi_dir):
    """Compute average rhythm metrics for all MIDI files in a directory."""
    midi_files = [f for f in os.listdir(midi_dir) if f.endswith((".mid", ".midi"))]
    
    if not midi_files:
        return {}
    
    metrics_list = []
    for f in midi_files:
        m = rhythm_from_midi(os.path.join(midi_dir, f))
        metrics_list.append(m)
    
    # Average
    keys = ["diversity", "regularity", "num_notes"]
    avg = {}
    for k in keys:
        values = [m[k] for m in metrics_list]
        avg[k] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    
    return avg
