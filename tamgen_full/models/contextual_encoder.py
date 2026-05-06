import torch
import torch.nn as nn
from tamgen_full.models.layers import TransformerBlock


class ContextualEncoder(nn.Module):
    def __init__(self, vocab_size, hidden_dim=256, layers=4, num_heads=8, dropout=0.1):
        super().__init__()
        self.smiles_embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList([TransformerBlock(hidden_dim, num_heads, dropout) for _ in range(layers)])
        self.mu = nn.Linear(hidden_dim, hidden_dim)
        self.logvar = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, pocket_repr, seed_ids=None, seed_mask=None):
        if seed_ids is None:
            pooled = pocket_repr.mean(dim=1)
            mu = self.mu(pooled)
            logvar = self.logvar(pooled)
            return mu, logvar
        s = self.smiles_embed(seed_ids)
        x = torch.cat([pocket_repr, s], dim=1)
        kpm = None
        for layer in self.layers:
            x = layer(x, key_padding_mask=kpm)
        pooled = x[:, : pocket_repr.size(1)].mean(dim=1)
        return self.mu(pooled), self.logvar(pooled)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
