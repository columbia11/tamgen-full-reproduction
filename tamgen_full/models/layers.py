import math
import torch
import torch.nn as nn


class DistanceAwareSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1, tau: float = 10.0, use_dist_attn: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        self.tau = tau
        self.use_dist_attn = use_dist_attn

    def forward(self, x, coords, mask):
        b, n, d = x.shape
        q = self.q(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.use_dist_attn:
            dist = torch.cdist(coords, coords, p=2)
            geo = torch.exp(-(dist ** 2) / max(self.tau, 1e-6)).unsqueeze(1)
            attn = attn + torch.log(geo + 1e-8)
        if mask is not None:
            attn_mask = mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(~attn_mask, float("-inf"))
        w = torch.softmax(attn, dim=-1)
        w = self.dropout(w)
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(b, n, d)
        return self.o(out)


class FFN(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = FFN(dim, dropout)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.do = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        y, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.n1(x + self.do(y))
        x = self.n2(x + self.do(self.ffn(x)))
        return x
