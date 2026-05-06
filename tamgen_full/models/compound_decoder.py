import torch
import torch.nn as nn


class DecoderBlock(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.n3 = nn.LayerNorm(dim)
        self.do = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_key_padding_mask=None):
        y, _ = self.self_attn(x, x, x, attn_mask=tgt_mask)
        x = self.n1(x + self.do(y))
        y, _ = self.cross_attn(x, memory, memory, key_padding_mask=memory_key_padding_mask)
        x = self.n2(x + self.do(y))
        x = self.n3(x + self.do(self.ffn(x)))
        return x


class CompoundDecoder(nn.Module):
    def __init__(self, vocab_size, dim=256, layers=6, num_heads=8, dropout=0.1, max_len=128):
        super().__init__()
        self.token = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.layers = nn.ModuleList([DecoderBlock(dim, num_heads, dropout) for _ in range(layers)])
        self.out = nn.Linear(dim, vocab_size)
        self.max_len = max_len

    def forward(self, ids, memory, memory_key_padding_mask=None):
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0)
        x = self.token(ids) + self.pos(pos)
        causal = torch.triu(torch.full((t, t), float("-inf"), device=ids.device), diagonal=1)
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=causal, memory_key_padding_mask=memory_key_padding_mask)
        return self.out(x)
