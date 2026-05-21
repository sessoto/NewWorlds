"""
Modelo Conv1D + BiLSTM para curvas de luz plegadas.

Default: una sola vista global (SEQ_LEN=200). Si use_local_view=True, agrega
una rama Conv1D paralela sobre la vista local (SEQ_LEN_LOCAL=61, ±3×duración
alrededor de T0) — arquitectura estilo Astronet (Shallue & Vanderburg 2018).

Input:
  - x_global: (batch, 200, 1)   — siempre
  - shape_feat: (batch,)          — siempre
  - x_local:  (batch, 61, 1)    — solo si use_local_view=True
Output: (batch,) — logit crudo (BCEWithLogitsLoss aplica sigmoid).
"""

import torch
import torch.nn as nn


SEQ_LEN_LOCAL = 61
LOCAL_EMBED   = 32   # dimensión del embedding tras la rama local


class FoldedTransitClassifier(nn.Module):
    def __init__(self, hidden_size: int = 32, dropout: float = 0.3,
                 use_local_view: bool = False,
                 num_lstm_layers: int = 1,
                 lstm_internal_dropout: float = 0.0,
                 conv_channels: tuple = (16, 32),
                 conv_kernels:  tuple = (5, 3)):
        super().__init__()
        self.use_local_view = use_local_view
        c1, c2 = conv_channels
        k1, k2 = conv_kernels

        # ---- Rama global ----
        self.conv = nn.Sequential(
            nn.Conv1d(1,  c1, kernel_size=k1, padding=k1 // 2),
            nn.ReLU(),
            nn.MaxPool1d(2),                  # 200 → 100
            nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
            nn.ReLU(),
            nn.MaxPool1d(2),                  # 100 → 50
        )
        self.lstm = nn.LSTM(
            input_size=c2,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_internal_dropout if num_lstm_layers > 1 else 0.0,
        )

        # ---- Rama local (opcional) ----
        if use_local_view:
            self.conv_local = nn.Sequential(
                nn.Conv1d(1,  c1, kernel_size=k1, padding=k1 // 2),
                nn.ReLU(),
                nn.MaxPool1d(2),               # 61 → 30
                nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
                nn.ReLU(),
                nn.MaxPool1d(2),               # 30 → 15
            )
            # Tras conv local: (B, c2, 15). Flatten → c2*15 → Linear → LOCAL_EMBED.
            self.fc_local = nn.Sequential(
                nn.Flatten(),
                nn.Linear(c2 * 15, LOCAL_EMBED),
                nn.ReLU(),
            )

        # Dimensión de entrada al clasificador: global (2h) + shape_feat (1) [+ local (LOCAL_EMBED)]
        head_in = hidden_size * 2 + 1 + (LOCAL_EMBED if use_local_view else 0)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 1),
        )

    def forward(self, x: torch.Tensor, shape_feat: torch.Tensor,
                x_local: torch.Tensor | None = None) -> torch.Tensor:
        # --- Rama global ---
        x = x.transpose(1, 2)                 # (B, 1, 200)
        x = self.conv(x)                      # (B, 32, 50)
        x = x.transpose(1, 2)                 # (B, 50, 32)
        _, (hidden, _) = self.lstm(x)
        combined = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (B, 2h)
        combined = torch.cat([combined, shape_feat.unsqueeze(-1)], dim=1)  # (B, 2h+1)

        # --- Rama local ---
        if self.use_local_view:
            if x_local is None:
                raise ValueError("use_local_view=True pero no se pasó x_local en forward")
            xl = x_local.transpose(1, 2)      # (B, 1, 61)
            xl = self.conv_local(xl)          # (B, 32, 15)
            xl = self.fc_local(xl)            # (B, LOCAL_EMBED)
            combined = torch.cat([combined, xl], dim=1)

        return self.classifier(combined).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("=== Global only ===")
    m = FoldedTransitClassifier()
    print(f"  Parámetros: {count_parameters(m):,}")
    out = m(torch.randn(8, 200, 1), torch.rand(8))
    print(f"  Output: {out.shape}")

    print("\n=== Global + Local (Astronet-style) ===")
    m2 = FoldedTransitClassifier(use_local_view=True)
    print(f"  Parámetros: {count_parameters(m2):,}")
    out = m2(torch.randn(8, 200, 1), torch.rand(8), x_local=torch.randn(8, 61, 1))
    print(f"  Output: {out.shape}")
