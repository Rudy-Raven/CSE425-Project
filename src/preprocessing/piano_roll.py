import os
import numpy as np
import pretty_midi

from src.preprocessing.midi_parser import discover_midi_files
from src.config import RAW_MIDI_DIR, PIANO_ROLL_DIR, PIANO_ROLL_FS

MIDI_DIR = os.path.join(RAW_MIDI_DIR, "maestro-v3.0.0")
OUTPUT_DIR = PIANO_ROLL_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)

def midi_to_piano_roll(midi_path, fs=PIANO_ROLL_FS):
    midi_data = pretty_midi.PrettyMIDI(midi_path)
    piano_roll = midi_data.get_piano_roll(fs=fs)

    piano_roll = (piano_roll > 0).astype(np.float32)
    piano_roll = piano_roll.T

    return piano_roll

def main():
    files = discover_midi_files(MIDI_DIR)

    print(f"Found {len(files)} MIDI files")

    for i, path in enumerate(files):
        filename = os.path.basename(path)

        try:
            piano_roll = midi_to_piano_roll(path)

            save_name = os.path.splitext(filename)[0] + ".npy"
            save_path = os.path.join(OUTPUT_DIR, save_name)

            np.save(save_path, piano_roll)

            print(f"[{i+1}/{len(files)}] Saved: {save_name}, shape={piano_roll.shape}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()