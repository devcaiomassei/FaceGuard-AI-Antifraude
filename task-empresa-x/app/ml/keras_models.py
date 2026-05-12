from typing import Any

from app.providers.deep_learning import MissingModelDependency


def require_tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise MissingModelDependency("Instale o extra ml para usar TensorFlow/Keras.") from exc
    return tf


def build_functional_face_verifier(embedding_size: int = 128) -> Any:
    tf = require_tensorflow()
    left = tf.keras.Input(shape=(embedding_size,), name="left_embedding")
    right = tf.keras.Input(shape=(embedding_size,), name="right_embedding")
    absolute = tf.keras.layers.Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))([left, right])
    product = tf.keras.layers.Multiply()([left, right])
    features = tf.keras.layers.Concatenate()([left, right, absolute, product])
    hidden = tf.keras.layers.Dense(256, activation="relu")(features)
    hidden = tf.keras.layers.Dropout(0.25)(hidden)
    hidden = tf.keras.layers.Dense(64, activation="relu")(hidden)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="match_score")(hidden)
    return tf.keras.Model(inputs=[left, right], outputs=output, name="functional_face_verifier")


def build_subclassed_multimodal_model(embedding_size: int = 128, metadata_size: int = 16) -> Any:
    tf = require_tensorflow()

    class MultimodalFraudModel(tf.keras.Model):
        def __init__(self) -> None:
            super().__init__()
            self.embedding_branch = tf.keras.Sequential(
                [
                    tf.keras.layers.Dense(128, activation="relu"),
                    tf.keras.layers.LayerNormalization(),
                ]
            )
            self.metadata_branch = tf.keras.Sequential(
                [
                    tf.keras.layers.Dense(64, activation="relu"),
                    tf.keras.layers.LayerNormalization(),
                ]
            )
            self.fusion = tf.keras.Sequential(
                [
                    tf.keras.layers.Dense(128, activation="relu"),
                    tf.keras.layers.Dropout(0.2),
                    tf.keras.layers.Dense(1, activation="sigmoid"),
                ]
            )

        def call(self, inputs: dict[str, Any], training: bool = False) -> Any:
            embedding = self.embedding_branch(inputs["embedding"], training=training)
            metadata = self.metadata_branch(inputs["metadata"], training=training)
            return self.fusion(tf.concat([embedding, metadata], axis=-1), training=training)

    model = MultimodalFraudModel()
    model.build(
        {
            "embedding": (None, embedding_size),
            "metadata": (None, metadata_size),
        }
    )
    return model
