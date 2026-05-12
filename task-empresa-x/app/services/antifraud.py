from uuid import UUID

from app.core.config import Settings
from app.domain.models import EvidenceMetadata, FaceMatchResult, FraudDecision, FraudSignal
from app.domain.scoring import FraudScorer
from app.services.biometrics import EvidenceClassifier
from app.services.preprocessing import PreprocessingResult
from app.services.visual_detection import VisualDetectionService


class AntifraudEngine:
    def __init__(
        self,
        settings: Settings,
        visual_detection: VisualDetectionService,
        evidence_classifier: EvidenceClassifier,
    ) -> None:
        self.settings = settings
        self.visual_detection = visual_detection
        self.evidence_classifier = evidence_classifier
        self.scorer = FraudScorer(settings)

    def evaluate(
        self,
        case_id: UUID,
        evidence: EvidenceMetadata,
        payload: bytes,
        face_match: FaceMatchResult | None,
        preprocessing: PreprocessingResult | None = None,
        extra_signals: list[FraudSignal] | None = None,
    ) -> FraudDecision:
        detections = self.visual_detection.detect(payload)
        visual_signals = self.visual_detection.fraud_signals(detections)
        quality_signals = self.evidence_classifier.classify_quality(evidence, payload)
        preprocessing_signals = self._preprocessing_signals(preprocessing)
        signals = [
            FraudSignal(code=code, score=score, weight=self._weight(code))
            for code, score in {**visual_signals, **quality_signals, **preprocessing_signals}.items()
        ]
        signals.extend(extra_signals or [])
        if face_match and not face_match.matched:
            signals.append(FraudSignal(code="face_mismatch", score=0.95, weight=1.0))
        return self.scorer.decide(case_id=case_id, signals=signals, face_match=face_match)

    def _preprocessing_signals(
        self,
        preprocessing: PreprocessingResult | None,
    ) -> dict[str, float]:
        if preprocessing is None:
            return {}
        signals: dict[str, float] = {}
        if preprocessing.face_bbox is None:
            signals["preprocessing_face_not_aligned"] = 0.55
        if preprocessing.quality["brightness"] < 0.12 or preprocessing.quality["brightness"] > 0.92:
            signals["invalid_lighting"] = 0.58
        if preprocessing.quality["sharpness"] < 0.05:
            signals["low_sharpness"] = 0.6
        return signals

    def _weight(self, code: str) -> float:
        weights = {
            "face_not_detected": 1.0,
            "multiple_faces": 0.9,
            "suspicious_object_in_scene": 0.8,
            "image_quality_low": 0.45,
            "blank_or_replayed_payload": 0.95,
            "preprocessing_face_not_aligned": 0.55,
            "invalid_lighting": 0.5,
            "low_sharpness": 0.55,
        }
        return weights.get(code, 0.5)
