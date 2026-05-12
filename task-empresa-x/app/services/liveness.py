from app.domain.models import FraudSignal
from app.services.preprocessing import PreprocessingResult


class LivenessService:
    def evaluate_image(self, preprocessing: PreprocessingResult, payload: bytes) -> list[FraudSignal]:
        signals: list[FraudSignal] = []
        quality = preprocessing.quality
        if preprocessing.face_bbox is None:
            signals.append(FraudSignal(code="liveness_face_missing", score=0.9, weight=0.9))
        if quality["sharpness"] < 0.08:
            signals.append(FraudSignal(code="spoof_blur_or_flat_texture", score=0.65, weight=0.65))
        if quality["contrast"] < 0.08:
            signals.append(FraudSignal(code="spoof_low_texture_variance", score=0.62, weight=0.6))
        if self._contains_deepfake_marker(payload):
            signals.append(FraudSignal(code="deepfake_suspected", score=0.92, weight=0.95))
        return signals

    def evaluate_temporal(
        self,
        current_embedding: list[float],
        previous_embedding: list[float] | None,
        repeated_hash: bool,
    ) -> list[FraudSignal]:
        signals: list[FraudSignal] = []
        if repeated_hash:
            signals.append(FraudSignal(code="replay_attack_repeated_frame", score=0.9, weight=0.95))
        if previous_embedding is not None:
            drift = self._mean_absolute_distance(current_embedding, previous_embedding)
            if drift < 0.0005:
                signals.append(FraudSignal(code="temporal_static_face", score=0.72, weight=0.75))
            if drift > 0.4:
                signals.append(FraudSignal(code="temporal_identity_inconsistency", score=0.85, weight=0.85))
        return signals

    def _contains_deepfake_marker(self, payload: bytes) -> bool:
        sample = payload[:4096].lower()
        return b"deepfake" in sample or b"gan" in sample or b"synthetic" in sample

    def _mean_absolute_distance(self, left: list[float], right: list[float]) -> float:
        if len(left) != len(right) or not left:
            return 1.0
        return sum(abs(a - b) for a, b in zip(left, right, strict=True)) / len(left)
