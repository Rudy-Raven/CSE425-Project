# src/preprocessing/tokenizer.py
"""
Event-based MIDI tokenizer for Transformer-based music generation.
Converts MIDI → token sequences and back.

Token vocabulary:
  0-127:   note_on(pitch)
  128-255: note_off(pitch)
  256-355: time_shift(1..100)  — each unit = 10ms
  356-387: velocity(1..32)     — quantized to 32 bins
  388:     PAD token
  389:     BOS (begin of sequence)
  390:     EOS (end of sequence)
"""
import json
import os
import numpy as np
import pretty_midi

# Vocabulary constants
NOTE_ON_OFFSET = 0
NOTE_OFF_OFFSET = 128
TIME_SHIFT_OFFSET = 256
VELOCITY_OFFSET = 356
PAD_TOKEN = 388
BOS_TOKEN = 389
EOS_TOKEN = 390
VOCAB_SIZE = 391

# Quantization
NUM_VELOCITY_BINS = 32
MAX_TIME_SHIFT = 100    # each unit = 10ms, max = 1 second
TIME_SHIFT_UNIT = 0.01  # 10ms


def velocity_to_bin(velocity):
    """Quantize MIDI velocity (0-127) to bin (0-31)."""
    return min(int(velocity * NUM_VELOCITY_BINS / 128), NUM_VELOCITY_BINS - 1)


def bin_to_velocity(bin_idx):
    """Convert velocity bin back to MIDI velocity."""
    return int((bin_idx + 0.5) * 128 / NUM_VELOCITY_BINS)


def midi_to_tokens(midi_path, max_length=None):
    """
    Convert a MIDI file to a sequence of event tokens.
    
    Returns:
        List[int]: token sequence
    """
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return []

    # Collect all note events across non-drum instruments
    events = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            events.append(("note_on", note.start, note.pitch, note.velocity))
            events.append(("note_off", note.end, note.pitch, 0))

    if len(events) == 0:
        return []

    # Sort by time, then note_off before note_on at same time
    events.sort(key=lambda e: (e[1], 0 if e[0] == "note_off" else 1))

    tokens = [BOS_TOKEN]
    current_time = 0.0

    for event_type, time, pitch, velocity in events:
        # Encode time shift
        dt = time - current_time
        if dt > 0:
            # Break into chunks of MAX_TIME_SHIFT.
            # Use ceil + minimum 1 step so tiny positive dt does not cause shift=0 infinite loops.
            remaining = dt
            while remaining > 1e-9:
                shift = min(int(np.ceil(remaining / TIME_SHIFT_UNIT)), MAX_TIME_SHIFT)
                shift = max(1, shift)
                tokens.append(TIME_SHIFT_OFFSET + shift - 1)
                remaining -= shift * TIME_SHIFT_UNIT
            current_time = time

        # Encode velocity (only for note_on)
        if event_type == "note_on":
            vel_bin = velocity_to_bin(velocity)
            tokens.append(VELOCITY_OFFSET + vel_bin)
            tokens.append(NOTE_ON_OFFSET + pitch)
        else:
            tokens.append(NOTE_OFF_OFFSET + pitch)

        if max_length and len(tokens) >= max_length - 1:
            break

    tokens.append(EOS_TOKEN)
    return tokens


def tokens_to_midi(tokens, output_path=None):
    """
    Convert a token sequence back to a PrettyMIDI object.
    
    Args:
        tokens: List[int] token sequence
        output_path: Optional path to save MIDI file
        
    Returns:
        PrettyMIDI object
    """
    pm = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano

    current_time = 0.0
    current_velocity = 80
    active_notes = {}  # pitch -> (start_time, velocity)

    for token in tokens:
        if token == PAD_TOKEN or token == BOS_TOKEN or token == EOS_TOKEN:
            continue

        if NOTE_ON_OFFSET <= token < NOTE_OFF_OFFSET:
            pitch = token - NOTE_ON_OFFSET
            active_notes[pitch] = (current_time, current_velocity)

        elif NOTE_OFF_OFFSET <= token < TIME_SHIFT_OFFSET:
            pitch = token - NOTE_OFF_OFFSET
            if pitch in active_notes:
                start_time, velocity = active_notes.pop(pitch)
                end_time = max(current_time, start_time + 0.01)
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=start_time,
                    end=end_time,
                )
                instrument.notes.append(note)

        elif TIME_SHIFT_OFFSET <= token < VELOCITY_OFFSET:
            shift = (token - TIME_SHIFT_OFFSET + 1) * TIME_SHIFT_UNIT
            current_time += shift

        elif VELOCITY_OFFSET <= token < PAD_TOKEN:
            vel_bin = token - VELOCITY_OFFSET
            current_velocity = bin_to_velocity(vel_bin)

    # Close any remaining active notes
    for pitch, (start_time, velocity) in active_notes.items():
        note = pretty_midi.Note(
            velocity=velocity,
            pitch=pitch,
            start=start_time,
            end=current_time + 0.1,
        )
        instrument.notes.append(note)

    pm.instruments.append(instrument)

    if output_path:
        pm.write(output_path)

    return pm


def tokenize_dataset(midi_files, max_length=512, save_path=None, verbose=False, progress_every=10):
    """
    Tokenize a list of MIDI files into padded sequences.
    
    Returns:
        np.ndarray of shape (N, max_length)
    """
    all_sequences = []

    total_files = len(midi_files)
    for idx, midi_path in enumerate(midi_files, start=1):
        if verbose:
            print(f"[tokenize] {idx}/{total_files}: {midi_path}")
        elif progress_every and (idx == 1 or idx % progress_every == 0 or idx == total_files):
            print(f"[tokenize] Processed {idx}/{total_files} files...")
        tokens = midi_to_tokens(midi_path, max_length=max_length)
        if len(tokens) < 10:  # skip very short sequences
            if verbose:
                print(f"[tokenize] Skipped short/invalid sequence: {midi_path}")
            continue

        # Pad or truncate
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
        else:
            tokens = tokens + [PAD_TOKEN] * (max_length - len(tokens))

        all_sequences.append(tokens)

    result = np.array(all_sequences, dtype=np.int64)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, result)
        print(f"Saved tokenized dataset: {result.shape} → {save_path}")

    return result


def save_vocabulary(save_path):
    """Save vocabulary mapping to JSON for reference."""
    vocab = {}
    for i in range(128):
        vocab[str(i)] = f"note_on({i})"
    for i in range(128):
        vocab[str(128 + i)] = f"note_off({i})"
    for i in range(100):
        vocab[str(256 + i)] = f"time_shift({(i+1)*10}ms)"
    for i in range(32):
        vocab[str(356 + i)] = f"velocity({bin_to_velocity(i)})"
    vocab[str(PAD_TOKEN)] = "PAD"
    vocab[str(BOS_TOKEN)] = "BOS"
    vocab[str(EOS_TOKEN)] = "EOS"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(vocab, f, indent=2)
    print(f"Vocabulary saved to {save_path}")
