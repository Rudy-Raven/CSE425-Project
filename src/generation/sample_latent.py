# src/generation/sample_latent.py
"""
Utility for latent space exploration.
Supports grid sampling, interpolation, and random sampling.
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.config import DEVICE, VAE_LATENT_DIM, SEQ_LENGTH, OUTPUT_DIR


def random_sample(model, num_samples=1, latent_dim=VAE_LATENT_DIM, seq_len=SEQ_LENGTH):
    """Sample z ~ N(0, I) and decode."""
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim).to(DEVICE)
        output = model.decode(z, seq_len)
        output = torch.sigmoid(output)
    return output.cpu().numpy(), z.cpu().numpy()


def interpolate(model, z1, z2, num_steps=10, seq_len=SEQ_LENGTH):
    """Linear interpolation between two latent vectors."""
    model.eval()
    results = []
    with torch.no_grad():
        for i in range(num_steps):
            alpha = i / (num_steps - 1)
            z = (1 - alpha) * z1 + alpha * z2
            if not isinstance(z, torch.Tensor):
                z = torch.tensor(z, dtype=torch.float32)
            z = z.to(DEVICE)
            if z.dim() == 1:
                z = z.unsqueeze(0)
            output = model.decode(z, seq_len)
            output = torch.sigmoid(output)
            results.append(output.cpu().numpy())
    return results


def grid_sample(model, dim1=0, dim2=1, grid_size=5, scale=2.0,
                latent_dim=VAE_LATENT_DIM, seq_len=SEQ_LENGTH):
    """Sample a 2D grid in the latent space."""
    model.eval()
    results = []
    coords = np.linspace(-scale, scale, grid_size)
    
    with torch.no_grad():
        for v1 in coords:
            row = []
            for v2 in coords:
                z = torch.zeros(1, latent_dim).to(DEVICE)
                z[0, dim1] = v1
                z[0, dim2] = v2
                output = model.decode(z, seq_len)
                output = torch.sigmoid(output)
                row.append(output.cpu().numpy())
            results.append(row)
    return results, coords
