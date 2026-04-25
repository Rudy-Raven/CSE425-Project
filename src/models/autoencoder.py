# src/models/autoencoder.py
"""
Task 1: LSTM Autoencoder for Single-Genre Music Generation.

Encoder:  z = f_φ(X)
Decoder:  X̂ = g_θ(z)
Loss:     L_AE = Σ ‖x_t - x̂_t‖²
"""
import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size=128, hidden_size=256, latent_size=64, num_layers=1):
        super(LSTMAutoencoder, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_layers = num_layers

        # Encoder: LSTM → linear → latent
        self.encoder_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc_enc = nn.Linear(hidden_size, latent_size)

        # Decoder: latent → linear → LSTM → output
        self.fc_dec = nn.Linear(latent_size, hidden_size)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    def encode(self, x):
        """Encode input sequence to latent vector z."""
        _, (hidden, _) = self.encoder_lstm(x)
        z = self.fc_enc(hidden[-1])  # use last layer hidden state
        return z

    def decode(self, z, seq_len):
        """Decode latent vector z to reconstructed sequence."""
        decoder_input = self.fc_dec(z).unsqueeze(1).repeat(1, seq_len, 1)
        lstm_out, _ = self.decoder_lstm(decoder_input)
        output = self.output_layer(lstm_out)
        return output

    def forward(self, x):
        """Full forward pass: encode → decode."""
        z = self.encode(x)
        output = self.decode(z, x.size(1))
        return output