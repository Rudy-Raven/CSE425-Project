# src/models/transformer.py
"""
Task 3: Transformer-Based Music Generator.

Autoregressive probability:  p(X) = Π p(x_t | x_{<t})
Training loss:               L_TR = -Σ log p_θ(x_t | x_{<t})
Perplexity:                  exp(L_TR / T)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model, max_len=2048, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MusicTransformer(nn.Module):
    """
    Decoder-only Transformer for autoregressive music generation.
    """

    def __init__(
        self,
        vocab_size=391,
        d_model=256,
        nhead=4,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.1,
        max_seq_len=512,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)

        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        # Output projection
        self.output_proj = nn.Linear(d_model, vocab_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _generate_causal_mask(self, seq_len, device):
        """Generate causal attention mask (upper triangular = -inf)."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask

    def forward(self, x, pad_mask=None):
        """
        Forward pass for training.
        
        Args:
            x: Token indices (batch, seq_len)
            pad_mask: Boolean mask for padded positions (batch, seq_len), True = ignore
            
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        seq_len = x.size(1)

        # Embed tokens + positional encoding
        embedded = self.token_embedding(x) * math.sqrt(self.d_model)
        embedded = self.pos_encoding(embedded)

        # Causal mask
        causal_mask = self._generate_causal_mask(seq_len, x.device)

        # Dummy memory (decoder-only, memory is zero)
        memory = torch.zeros(x.size(0), 1, self.d_model, device=x.device)

        # Decoder forward
        output = self.transformer_decoder(
            embedded,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )

        # Project to vocabulary
        logits = self.output_proj(output)
        return logits

    @torch.no_grad()
    def generate(self, start_tokens, max_length=512, temperature=1.0, top_k=50):
        """
        Autoregressive generation: x_t ~ p_θ(x_t | x_{<t})
        
        Args:
            start_tokens: Initial token sequence (1D tensor or list)
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_k: Top-k filtering
            
        Returns:
            List[int]: Generated token sequence
        """
        self.eval()
        device = next(self.parameters()).device

        if isinstance(start_tokens, list):
            tokens = torch.tensor(start_tokens, dtype=torch.long, device=device)
        else:
            tokens = start_tokens.to(device)

        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)  # (1, seq_len)

        from src.preprocessing.tokenizer import EOS_TOKEN, PAD_TOKEN

        for _ in range(max_length - tokens.size(1)):
            # Only use last max_seq_len tokens
            input_tokens = tokens[:, -self.max_seq_len :]

            logits = self.forward(input_tokens)
            next_logits = logits[:, -1, :] / temperature

            # Top-k filtering
            if top_k > 0:
                values, _ = torch.topk(next_logits, top_k)
                min_val = values[:, -1].unsqueeze(-1)
                next_logits = torch.where(
                    next_logits < min_val,
                    torch.full_like(next_logits, float("-inf")),
                    next_logits,
                )

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat([tokens, next_token], dim=1)

            # Stop at EOS
            if next_token.item() == EOS_TOKEN:
                break

        return tokens.squeeze(0).cpu().tolist()

    def compute_perplexity(self, logits, targets, pad_token=388):
        """
        Compute perplexity: exp(1/T * L_TR)
        
        Args:
            logits: (batch, seq_len, vocab_size)
            targets: (batch, seq_len)
            pad_token: token to ignore in loss
        """
        # Flatten
        B, T, V = logits.shape
        logits_flat = logits.reshape(-1, V)
        targets_flat = targets.reshape(-1)

        # Cross-entropy loss ignoring pad tokens
        loss = F.cross_entropy(logits_flat, targets_flat, ignore_index=pad_token)
        perplexity = torch.exp(loss)
        return perplexity.item(), loss.item()
