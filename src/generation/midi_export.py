# src/generation/midi_export.py
"""
Centralized MIDI export utilities.
Converts piano-roll and token sequences to MIDI files.
"""
import os
import numpy as np
import pretty_midi


def piano_roll_to_midi(
    piano_roll,
    output_path,
    threshold=0.3,
    time_step=0.125,
    program=0,
    velocity=90,
    tempo=120.0,
    min_note_duration_steps=2,
    min_pitch=21,
    max_pitch=108,
):
    """
    Convert a piano-roll matrix to a MIDI file.
    
    Args:
        piano_roll: np.ndarray of shape (seq_len, 128)
        output_path: path to save MIDI file
        threshold: binarization threshold
        time_step: seconds per time step (default: 0.125 = 8 steps/sec)
        program: MIDI program number (0=Acoustic Grand Piano)
        velocity: note velocity
        tempo: BPM for the MIDI file
        min_note_duration_steps: drop very short notes (reduces beep artifacts)
        min_pitch: minimum allowed pitch (A0 = 21 for piano)
        max_pitch: maximum allowed pitch (C8 = 108 for piano)
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Binarize
    binary = (piano_roll > threshold).astype(int)

    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    instrument = pretty_midi.Instrument(program=program)

    time_steps, pitches = binary.shape

    for pitch in range(pitches):
        if pitch < min_pitch or pitch > max_pitch:
            continue
        active = False
        start_time = 0.0
        start_step = 0

        for t in range(time_steps):
            note_on = binary[t, pitch] > 0

            if note_on and not active:
                active = True
                start_time = t * time_step
                start_step = t
            elif not note_on and active:
                end_time = t * time_step
                duration_steps = t - start_step
                if end_time > start_time and duration_steps >= min_note_duration_steps:
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=pitch,
                        start=start_time,
                        end=end_time,
                    )
                    instrument.notes.append(note)
                active = False

        # Close any remaining active notes
        if active:
            end_time = time_steps * time_step
            duration_steps = time_steps - start_step
            if end_time > start_time and duration_steps >= min_note_duration_steps:
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=start_time,
                    end=end_time,
                )
                instrument.notes.append(note)

    pm.instruments.append(instrument)
    pm.write(output_path)
    return pm


def batch_export(piano_rolls, output_dir, prefix="sample", **kwargs):
    """Export a batch of piano rolls to MIDI files."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for i, roll in enumerate(piano_rolls):
        path = os.path.join(output_dir, f"{prefix}_{i+1}.mid")
        piano_roll_to_midi(roll, path, **kwargs)
        paths.append(path)
    return paths


def validate_midi(midi_path):
    """Check if a MIDI file is valid and has notes."""
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        total_notes = sum(len(inst.notes) for inst in pm.instruments)
        duration = pm.get_end_time()
        return {
            "valid": True,
            "notes": total_notes,
            "duration": duration,
            "instruments": len(pm.instruments),
        }
    except Exception as e:
        return {"valid": False, "error": str(e)}
