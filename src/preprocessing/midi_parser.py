# src/preprocessing/midi_parser.py
"""
Unified MIDI loading with metadata extraction.
Supports MAESTRO dataset with genre proxy labeling.
"""
import os
import csv
import pretty_midi
import numpy as np


def load_midi(midi_path):
    """Load a MIDI file and return PrettyMIDI object."""
    return pretty_midi.PrettyMIDI(midi_path)


def extract_metadata(midi_path):
    """Extract musical metadata from a MIDI file for genre proxy labeling."""
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return None

    all_notes = []
    for inst in pm.instruments:
        if not inst.is_drum:
            all_notes.extend(inst.notes)

    if len(all_notes) == 0:
        return None

    pitches = [n.pitch for n in all_notes]
    durations = [n.end - n.start for n in all_notes]
    velocities = [n.velocity for n in all_notes]

    # Compute features for genre proxy
    tempo_estimates = pm.estimate_tempo()
    total_time = pm.get_end_time()
    note_density = len(all_notes) / max(total_time, 0.1)

    return {
        "path": midi_path,
        "num_notes": len(all_notes),
        "mean_pitch": np.mean(pitches),
        "std_pitch": np.std(pitches),
        "pitch_range": max(pitches) - min(pitches),
        "mean_duration": np.mean(durations),
        "std_duration": np.std(durations),
        "mean_velocity": np.mean(velocities),
        "std_velocity": np.std(velocities),
        "tempo": tempo_estimates,
        "total_time": total_time,
        "note_density": note_density,
    }


def assign_genre_proxy(metadata):
    """
    Assign a genre proxy label based on musical characteristics.
    Uses tempo, note density, and pitch range as heuristics.
    Categories: Classical, Jazz, Rock, Pop, Electronic
    """
    if metadata is None:
        return "Unknown"

    tempo = metadata["tempo"]
    density = metadata["note_density"]
    pitch_range = metadata["pitch_range"]
    mean_vel = metadata["mean_velocity"]

    # Heuristic classification based on musical features
    if tempo < 90 and density < 6:
        return "Classical"
    elif 90 <= tempo < 130 and density >= 6 and pitch_range > 40:
        return "Jazz"
    elif tempo >= 130 and mean_vel > 80:
        return "Rock"
    elif 100 <= tempo < 140 and density < 10:
        return "Pop"
    elif tempo >= 140 or density > 15:
        return "Electronic"
    else:
        return "Classical"  # default for MAESTRO


def load_maestro_metadata(maestro_dir):
    """Load MAESTRO CSV metadata if available."""
    csv_path = os.path.join(maestro_dir, "maestro-v3.0.0.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(maestro_dir, "maestro-v3.0.0.json")
        if not os.path.exists(csv_path):
            return None

    entries = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(row)
    return entries


def discover_midi_files(directory):
    """Recursively find all MIDI files in a directory."""
    midi_files = []
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith((".mid", ".midi")):
                midi_files.append(os.path.join(root, f))
    return sorted(midi_files)
