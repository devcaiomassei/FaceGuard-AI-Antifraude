from dataclasses import dataclass
from typing import Any


class MissingModelDependency(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    framework: str
    version: str
    task: str


class PyTorchModelFactory:
    def cnn_spoof_classifier(self, input_channels: int = 3, classes: int = 2) -> Any:
        try:
            import torch.nn as nn
        except ImportError as exc:
            raise MissingModelDependency("Instale o extra ml para usar modelos PyTorch.") from exc
        return nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, classes),
        )

    def temporal_lstm(self, feature_size: int = 128, hidden_size: int = 64, classes: int = 2) -> Any:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise MissingModelDependency("Instale o extra ml para usar modelos PyTorch.") from exc

        class TemporalLSTM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(feature_size, hidden_size, batch_first=True)
                self.head = nn.Linear(hidden_size, classes)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                output, _ = self.lstm(x)
                return self.head(output[:, -1, :])

        return TemporalLSTM()


class KerasModelFactory:
    def functional_verifier(self, embedding_size: int = 128) -> Any:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise MissingModelDependency("Instale o extra ml para usar modelos TensorFlow/Keras.") from exc
        left = tf.keras.Input(shape=(embedding_size,), name="left_embedding")
        right = tf.keras.Input(shape=(embedding_size,), name="right_embedding")
        distance = tf.keras.layers.Subtract()([left, right])
        features = tf.keras.layers.Concatenate()([left, right, distance])
        hidden = tf.keras.layers.Dense(128, activation="relu")(features)
        output = tf.keras.layers.Dense(1, activation="sigmoid")(hidden)
        return tf.keras.Model(inputs=[left, right], outputs=output, name="face_verifier")

    def subclassed_quality_model(self) -> Any:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise MissingModelDependency("Instale o extra ml para usar modelos TensorFlow/Keras.") from exc

        class QualityModel(tf.keras.Model):
            def __init__(self) -> None:
                super().__init__()
                self.conv = tf.keras.layers.Conv2D(32, 3, activation="relu")
                self.pool = tf.keras.layers.GlobalAveragePooling2D()
                self.score = tf.keras.layers.Dense(1, activation="sigmoid")

            def call(self, inputs: Any, training: bool = False) -> Any:
                x = self.conv(inputs)
                x = self.pool(x)
                return self.score(x)

        return QualityModel()
