import random

import numpy as np

from app.core.config import Settings
from app.domain.models import BiometricEmbedding, EvidenceMetadata


class FaceEmbeddingService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._insightface_model: object | None = None
        self._insightface_checked = False

    def extract(self, payload: bytes, subject_ref: str) -> BiometricEmbedding:
        insightface_vector = self._insightface_vector(payload)
        vector = insightface_vector or self._deterministic_vector(payload)
        return BiometricEmbedding(
            subject_ref=subject_ref,
            vector=vector,
            model_version="insightface-buffalo_l" if insightface_vector else self.settings.model_version,
        )

    def quality_score(self, payload: bytes) -> float:
        if not payload:
            return 0.0
        array = np.frombuffer(payload, dtype=np.uint8)
        entropy_proxy = float(np.std(array) / 128.0)
        return round(min(max(entropy_proxy, 0.0), 1.0), 4)

    def _deterministic_vector(self, payload: bytes) -> list[float]:
        seed = int.from_bytes(payload[:16].ljust(16, b"0"), "big", signed=False)
        generator = random.Random(seed)
        raw = np.array(
            [generator.uniform(-1.0, 1.0) for _ in range(self.settings.embedding_dimension)],
            dtype=np.float32,
        )
        norm = float(np.linalg.norm(raw))
        if norm == 0.0:
            return raw.tolist()
        return (raw / norm).round(6).tolist()

    def _insightface_vector(self, payload: bytes) -> list[float] | None:
        model = self._insightface()
        if model is None:
            return None
        image = self._decode_image(payload)
        if image is None:
            return None
        try:
            faces = model.get(image)
        except Exception:
            return None
        if not faces:
            return None
        embedding = np.asarray(faces[0].embedding, dtype=np.float32)
        norm = float(np.linalg.norm(embedding))
        if norm == 0.0:
            return None
        return (embedding / norm).round(6).tolist()

    def _insightface(self) -> object | None:
        if self._insightface_checked:
            return self._insightface_model
        self._insightface_checked = True
        try:
            import insightface
        except ImportError:
            return None
        try:
            model = insightface.app.FaceAnalysis(name="buffalo_l")
            model.prepare(ctx_id=-1)
        except Exception:
            return None
        self._insightface_model = model
        return self._insightface_model

    def _decode_image(self, payload: bytes) -> object | None:
        try:
            import cv2
        except ImportError:
            return None
        array = np.frombuffer(payload, dtype=np.uint8)
        return cv2.imdecode(array, cv2.IMREAD_COLOR)



class EvidenceClassifier:
    def classify_quality(self, evidence: EvidenceMetadata, payload: bytes) -> dict[str, float]:
        size_factor = min(evidence.size_bytes / 250_000, 1.0)
        blank_factor = 1.0 if len(set(payload[:512])) <= 2 else 0.0
        return {
            "image_quality_low": round(1.0 - size_factor, 4),
            "blank_or_replayed_payload": blank_factor,
        }
