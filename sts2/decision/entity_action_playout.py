from __future__ import annotations
import torch
from torch import nn



class EntityBlock(nn.Module):
    def __init__(self, width, heads, *, ffn_multiplier=2):
        super().__init__()
        self.width, self.heads = width, heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff1 = nn.Linear(width, ffn_multiplier * width)
        self.ff2 = nn.Linear(ffn_multiplier * width, width)

    def project(self, x):
        b, t, d = x.shape
        return (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        ).unbind(0)

    def attend(self, x, q, k, v, allowed):
        h = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.mix(h.transpose(1, 2).reshape_as(x))
        return x + self.ff2(torch.relu(self.ff1(self.norm2(x))))

    def forward(self, x, present):
        q, k, v = self.project(x)
        return self.attend(x, q, k, v, present[:, None, None, :])
