"""PyTorch Transformer regressor. PyTorch is an optional training dependency."""
from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - depends on optional install
    raise ImportError("Training requires PyTorch. Install with: pip install -e '.[train]'") from exc


class RULTransformer(nn.Module):
    def __init__(self, feature_count: int = 15, window_size: int = 30, d_model: int = 128,
                 n_heads: int = 4, num_layers: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.input_projection = nn.Linear(feature_count, d_model)
        self.position = nn.Parameter(torch.zeros(1, window_size, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=4*d_model,
                                           dropout=dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.regressor = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.encoder(x + self.position[:, :x.shape[1]])
        return self.regressor(self.norm(x.mean(dim=1))).squeeze(-1)
