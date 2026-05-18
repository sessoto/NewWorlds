"""
Modelo Conv1D + BiLSTM para curvas de luz plegadas (SEQ_LEN=200).
Los Conv1D extraen features locales (forma del tránsito) y la BiLSTM
captura el contexto temporal a lo largo de la fase.

Input:  (batch, SEQ_LEN, 1) — curva plegada y bin-eada
Output: (batch,) — logit crudo (BCEWithLogitsLoss aplica sigmoid internamente)
"""

import torch
import torch.nn as nn


class FoldedTransitClassifier(nn.Module):
    def __init__(self, hidden_size: int = 32, dropout: float = 0.3):
        super().__init__()
        # Conv1D espera (batch, channels, seq_len)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),                  # 200 → 100
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),                  # 100 → 50
        )
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        # +1 para shape_feat (bottom_range_fraction)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2 + 1, 1),
        )

    def forward(self, x: torch.Tensor, shape_feat: torch.Tensor) -> torch.Tensor:
        # x: (batch, SEQ_LEN, 1) → (batch, 1, SEQ_LEN) para Conv1d
        x = x.transpose(1, 2)
        x = self.conv(x)                      # (batch, 32, 50)
        x = x.transpose(1, 2)                 # (batch, 50, 32) para LSTM
        _, (hidden, _) = self.lstm(x)
        # hidden: (2, batch, hidden_size) — fwd + bwd del único layer
        combined = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (batch, hidden*2)
        combined = torch.cat([combined, shape_feat.unsqueeze(-1)], dim=1)  # (batch, hidden*2+1)
        return self.classifier(combined).squeeze(-1)           # (batch,)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = FoldedTransitClassifier()
    print(model)
    print(f"Parámetros entrenables: {count_parameters(model):,}")
    x = torch.randn(8, 200, 1)
    sf = torch.rand(8)
    out = model(x, sf)
    print(f"Output shape: {out.shape} | rango: [{out.min():.3f}, {out.max():.3f}]")
