from typing import Any

from app.providers.deep_learning import MissingModelDependency


def require_torch() -> tuple[Any, Any]:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise MissingModelDependency("Instale o extra ml para usar PyTorch.") from exc
    return torch, nn


def build_spoof_cnn(input_channels: int = 3, classes: int = 2) -> Any:
    _, nn = require_torch()

    class SpoofCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, classes))

        def forward(self, x: Any) -> Any:
            return self.head(self.features(x))

    return SpoofCNN()


def build_liveness_lstm(feature_size: int = 128, hidden_size: int = 128, classes: int = 2) -> Any:
    _, nn = require_torch()

    class LivenessLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.LSTM(feature_size, hidden_size, num_layers=2, batch_first=True)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Dropout(0.2),
                nn.Linear(hidden_size, classes),
            )

        def forward(self, sequence: Any) -> Any:
            output, _ = self.encoder(sequence)
            return self.head(output[:, -1, :])

    return LivenessLSTM()


def build_temporal_transformer(
    feature_size: int = 128,
    heads: int = 4,
    layers: int = 2,
    classes: int = 2,
) -> Any:
    torch, nn = require_torch()

    class TemporalTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=feature_size,
                nhead=heads,
                batch_first=True,
                dim_feedforward=feature_size * 4,
                dropout=0.1,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.position = nn.Parameter(torch.zeros(1, 512, feature_size))
            self.head = nn.Sequential(
                nn.LayerNorm(feature_size),
                nn.Linear(feature_size, classes),
            )

        def forward(self, sequence: Any) -> Any:
            length = sequence.shape[1]
            encoded = self.encoder(sequence + self.position[:, :length, :])
            return self.head(encoded.mean(dim=1))

    return TemporalTransformer()
