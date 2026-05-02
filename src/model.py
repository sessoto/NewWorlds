"""
BiLSTM bidireccional para clasificación de tránsitos planetarios.
Input:  (batch, SEQ_LEN, 1) — serie de tiempo de flujo normalizado
Output: (batch,) — logit crudo (BCEWithLogitsLoss aplica sigmoid internamente)
"""

import torch
import torch.nn as nn


class TransitClassifier(nn.Module):
    def __init__(self, hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, SEQ_LEN, 1)
        _, (hidden, _) = self.lstm(x)
        # hidden: (num_layers*2, batch, hidden_size)
        # Último layer, concatenamos dirección forward y backward
        fwd = hidden[-2]   # (batch, hidden_size)
        bwd = hidden[-1]   # (batch, hidden_size)
        combined = torch.cat([fwd, bwd], dim=1)   # (batch, hidden_size*2)
        return self.classifier(combined).squeeze(-1)   # (batch,)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = TransitClassifier()
    print(model)
    print(f"Parámetros entrenables: {count_parameters(model):,}")
    x = torch.randn(8, 4000, 1)
    out = model(x)
    print(f"Output shape: {out.shape} | rango: [{out.min():.3f}, {out.max():.3f}]")
