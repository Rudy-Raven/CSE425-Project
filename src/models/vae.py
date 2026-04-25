# src/models/vae.py
"""
Task 2: Variational Autoencoder (VAE) for Multi-Genre Music Generation.

Latent Distribution:  q_φ(z|X) = N(μ(X), σ(X))
Sampling:             z = μ + σ ⊙ ε,  ε ~ N(0, I)
Loss:                 L_VAE = L_recon + β · D_KL(q_φ(z|X) ‖ p(z))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MusicVAE(nn.Module):
    def __init__(self, input_size=128, hidden_size=256, latent_size=128, num_layers=2):
        super(MusicVAE, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_layers = num_layers

        # ── Encoder ─────────────────────────────────────────────
        self.encoder_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0,
        )
        # Separate heads for mean and log-variance
        self.fc_mu = nn.Linear(hidden_size, latent_size)
        self.fc_logvar = nn.Linear(hidden_size, latent_size)

        # ── Decoder ─────────────────────────────────────────────
        self.fc_dec = nn.Linear(latent_size, hidden_size)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    def encode(self, x):
        """Encode input to latent distribution parameters (μ, log σ²)."""
        _, (hidden, _) = self.encoder_lstm(x)
        h = hidden[-1]  # last layer hidden state: (batch, hidden_size)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = μ + σ ⊙ ε, ε ~ N(0, I)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z, seq_len):
        """Decode latent vector to reconstructed sequence."""
        decoder_input = self.fc_dec(z).unsqueeze(1).repeat(1, seq_len, 1)
        lstm_out, _ = self.decoder_lstm(decoder_input)
        output = self.output_layer(lstm_out)
        return output

    def forward(self, x):
        """Full forward pass: encode → reparameterize → decode."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z, x.size(1))
        return reconstruction, mu, logvar

    @staticmethod
    def kl_divergence(mu, logvar):
        """
        Compute KL divergence: D_KL(q(z|X) ‖ p(z))
        where p(z) = N(0, I).
        
        D_KL = -0.5 * Σ(1 + log σ² - μ² - σ²)
        """
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

    @staticmethod
    def vae_loss(x, reconstruction, mu, logvar, beta=1.0):
        """
        Compute VAE loss: L_VAE = L_recon + β · D_KL
        
        Args:
            x: Original input (batch, seq_len, input_size)
            reconstruction: Reconstructed output
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            beta: Weight for KL divergence (β-VAE)
        
        Returns:
            total_loss, recon_loss, kl_loss
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(reconstruction, x, reduction="mean")
        
        # KL divergence
        kl_loss = MusicVAE.kl_divergence(mu, logvar)
        
        # Total loss
        total_loss = recon_loss + beta * kl_loss
        
        return total_loss, recon_loss, kl_loss
