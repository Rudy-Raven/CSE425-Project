# src/config.py
import torch
import os

# ─── Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_MIDI_DIR = os.path.join(DATA_DIR, "raw_midi")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
PIANO_ROLL_DIR = os.path.join(PROCESSED_DIR, "piano_rolls")
SEQUENCE_DIR = os.path.join(PROCESSED_DIR, "train_sequences.npy")
TRAIN_SPLIT_DIR = os.path.join(DATA_DIR, "train_test_split")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# ─── Device ─────────────────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()

# ─── Data / Preprocessing ──────────────────────────────────────────
SEQ_LENGTH = 64          # time steps per sequence
STEP_SIZE = 16           # stride for windowing
PIANO_ROLL_FS = 8        # sampling rate (steps per second)
NUM_PITCHES = 128        # MIDI pitch range
TRAIN_RATIO = 0.8        # train/test split ratio

# ─── Shared Training ───────────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3

# ─── LSTM Autoencoder (Task 1) ─────────────────────────────────────
AE_HIDDEN_SIZE = 256
AE_LATENT_DIM = 64
AE_NUM_LAYERS = 1

# ─── VAE (Task 2) ──────────────────────────────────────────────────
VAE_HIDDEN_SIZE = 256
VAE_LATENT_DIM = 128
VAE_NUM_LAYERS = 2
VAE_BETA = 1.0           # KL weight (β-VAE)
VAE_EPOCHS = 30

# ─── Transformer (Task 3) ──────────────────────────────────────────
TF_VOCAB_SIZE = 388      # 128 note_on + 128 note_off + 100 time_shift + 32 velocity
TF_D_MODEL = 256
TF_NHEAD = 4
TF_NUM_LAYERS = 4
TF_DIM_FF = 512
TF_DROPOUT = 0.1
TF_MAX_SEQ_LEN = 512
TF_EPOCHS = 30

# ─── RLHF (Task 4) ─────────────────────────────────────────────────
RLHF_LR = 1e-4
RLHF_STEPS = 30
RLHF_BATCH_SIZE = 8

# ─── Generation ────────────────────────────────────────────────────
GEN_THRESHOLD = 0.3      # binarization threshold for piano roll
GEN_TEMPERATURE = 1.0    # sampling temperature for Transformer
GEN_TOP_K = 50           # top-k sampling