from __future__ import annotations
import torch
from torch import nn



def _embedding_dim_for(vocab_size: int) -> int:
    """Heuristic embedding width from vocabulary size (fasttext-style rule of
    thumb, ~1.6 * vocab**0.56, clamped). Used when the caller doesn't pin one."""
    raw = round(1.6 * vocab_size ** 0.56)
    return max(4, min(64, int(raw)))

class MapDAGEncoder(nn.Module):
    """Encode the full map as a directed acyclic graph.

    ``future`` is propagated from the Boss row toward the current row, so every
    node representation contains a learned summary of its descendants.  A
    second light pass propagates context from the current node down its edges;
    this preserves route identity when two branches later merge.
    """

    def __init__(self, room_dim: int, d_model: int, *, rows: int, cols: int):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.node = nn.Sequential(
            nn.Linear(room_dim + 5, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.child_message = nn.Linear(d_model, d_model, bias=False)
        self.future_update = nn.GRUCell(d_model, d_model)
        self.down_update = nn.GRUCell(d_model, d_model)
        self.output = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )

    def forward(self, room_embeddings: torch.Tensor, features: torch.Tensor):
        batch = room_embeddings.shape[0]
        node_features = features[..., :5]
        base = self.node(torch.cat([room_embeddings, node_features], dim=-1))
        grid = base.reshape(batch, self.rows, self.cols, -1)
        feature_grid = features.reshape(batch, self.rows, self.cols, -1)
        edges = feature_grid[..., 5:]

        # Reverse topological DP: each node receives a message from all of its
        # children in the next row.
        future_rows: list[torch.Tensor | None] = [None] * self.rows
        for row in range(self.rows - 1, -1, -1):
            if row == self.rows - 1:
                future_rows[row] = grid[:, row]
                continue
            degree = edges[:, row].sum(dim=-1, keepdim=True).clamp_min(1.0)
            child = torch.bmm(edges[:, row], future_rows[row + 1]) / degree
            shape = child.shape
            future_rows[row] = self.future_update(
                self.child_message(child).reshape(-1, shape[-1]),
                grid[:, row].reshape(-1, shape[-1]),
            ).reshape(shape)
        future = torch.stack(future_rows, dim=1)

        # Forward route context: only nodes marked current seed this pass;
        # subsequent messages follow the map edges toward descendants.
        down_rows: list[torch.Tensor] = [grid[:, 0] * feature_grid[:, 0, :, 2:3]]
        active_rows: list[torch.Tensor] = [feature_grid[:, 0, :, 2:3]]
        for row in range(self.rows - 1):
            incoming = torch.bmm(
                edges[:, row].transpose(1, 2), down_rows[row]
            )
            incoming_active = torch.bmm(
                edges[:, row].transpose(1, 2), active_rows[row]
            ).clamp_max(1.0)
            shape = incoming.shape
            updated = self.down_update(
                incoming.reshape(-1, shape[-1]),
                grid[:, row + 1].reshape(-1, shape[-1]),
            ).reshape(shape)
            seed = feature_grid[:, row + 1, :, 2:3]
            down_rows.append(updated * incoming_active + grid[:, row + 1] * seed)
            active_rows.append(torch.maximum(incoming_active, seed))
        down = torch.stack(down_rows, dim=1)

        encoded = self.output(torch.cat([grid, future, down], dim=-1))
        return encoded.reshape(batch, self.rows * self.cols, -1)
