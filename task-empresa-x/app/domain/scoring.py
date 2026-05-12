from uuid import UUID

from app.core.config import Settings
from app.domain.models import DecisionStatus, FaceMatchResult, FraudDecision, FraudSignal


class FraudScorer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def decide(
        self,
        case_id: UUID,
        signals: list[FraudSignal],
        face_match: FaceMatchResult | None,
    ) -> FraudDecision:
        total_weight = sum(signal.weight for signal in signals) or 1.0
        fraud_score = sum(signal.score * signal.weight for signal in signals) / total_weight
        reasons = self._build_reasons(signals, face_match)
        status = self._status(fraud_score, face_match)
        return FraudDecision(
            case_id=case_id,
            status=status,
            fraud_score=round(fraud_score, 4),
            face_match=face_match,
            signals=signals,
            reasons=reasons,
            model_version=self.settings.model_version,
        )

    def _status(
        self,
        fraud_score: float,
        face_match: FaceMatchResult | None,
    ) -> DecisionStatus:
        if fraud_score >= self.settings.fraud_rejection_threshold:
            return DecisionStatus.rejected
        if face_match and not face_match.matched:
            return DecisionStatus.rejected
        if fraud_score >= self.settings.fraud_rejection_threshold * 0.75:
            return DecisionStatus.review
        return DecisionStatus.approved

    def _build_reasons(
        self,
        signals: list[FraudSignal],
        face_match: FaceMatchResult | None,
    ) -> list[str]:
        reasons = [
            signal.code
            for signal in sorted(signals, key=lambda item: item.score * item.weight, reverse=True)
            if signal.score >= 0.5
        ]
        if face_match and not face_match.matched:
            reasons.append("face_mismatch")
        return reasons or ["low_risk"]
