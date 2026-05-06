import math
import torch
import torch.nn as nn
from tamgen_full.models.layers import DistanceAwareSelfAttention, FFN


class ProteinBlock(nn.Module):
    def __init__(self, dim, num_heads, dropout, tau, use_dist_attn=True):
        super().__init__()
        self.attn = DistanceAwareSelfAttention(dim, num_heads, dropout, tau, use_dist_attn=use_dist_attn)
        self.ffn = FFN(dim, dropout)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.do = nn.Dropout(dropout)

    def forward(self, x, coords, mask):
        x = self.n1(x + self.do(self.attn(x, coords, mask)))
        x = self.n2(x + self.do(self.ffn(x)))
        return x


class ProteinEncoder(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=8, layers=4, dropout=0.1, tau=10.0, use_dist_attn=True, use_coord_aug=True):
        super().__init__()
        self.aa_embed = nn.Embedding(20, hidden_dim)
        self.coord_proj = nn.Linear(3, hidden_dim)
        self.layers = nn.ModuleList([
            ProteinBlock(hidden_dim, num_heads, dropout, tau, use_dist_attn=use_dist_attn) for _ in range(layers)
        ])
        self.use_coord_aug = use_coord_aug

    def augment_coords(self, coords):
        # 期望输入是 [B, N, 3]
        # 如果是 [N, 3]，补一个 batch 维
        added_batch_dim = False
        if coords.ndim == 2 and coords.shape[-1] == 3:
            coords = coords.unsqueeze(0)
            added_batch_dim = True

        # 如果不是三维，直接报更清楚的错
        if coords.ndim != 3 or coords.shape[-1] != 3:
            raise ValueError(f"coords shape should be [B, N, 3] or [N, 3], but got {tuple(coords.shape)}")

        # 随机旋转（绕 z 轴的简化版本）
        theta = torch.rand(1, device=coords.device).item() * 2 * 3.1415926
        c = torch.cos(torch.tensor(theta, device=coords.device))
        s = torch.sin(torch.tensor(theta, device=coords.device))

        rot = torch.tensor([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0]
        ], device=coords.device, dtype=coords.dtype)

        coords = torch.matmul(coords, rot.T)

        # 随机平移
        shift = torch.randn(1, 1, 3, device=coords.device, dtype=coords.dtype) * 0.01
        coords = coords + shift

        if added_batch_dim:
            coords = coords.squeeze(0)

        return coords

    def forward(self, aa_ids, coords, mask):
        if self.use_coord_aug and self.training:
            coords = self.augment_coords(coords)

        x = self.aa_embed(aa_ids) + self.coord_proj(coords)
        for layer in self.layers:
            x = layer(x, coords, mask)
        return x