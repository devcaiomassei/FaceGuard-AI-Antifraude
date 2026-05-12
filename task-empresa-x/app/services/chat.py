from uuid import UUID

from app.domain.models import DecisionStatus, FraudDecision
from app.services.audit import AuditTrail
from app.storage.case_store import InMemoryCaseStore
from app.storage.vector_store import InMemoryVectorStore


class CaseChatService:
    def __init__(
        self,
        case_store: InMemoryCaseStore,
        audit: AuditTrail,
        vector_store: InMemoryVectorStore,
    ) -> None:
        self.case_store = case_store
        self.audit = audit
        self.vector_store = vector_store

    def answer(self, case_id: UUID, question: str) -> dict[str, object]:
        record = self.case_store.get(case_id)
        if record is None:
            return {"answer": "Caso nao encontrado.", "case_id": str(case_id), "evidence": []}
        decision = record.decision
        if decision is None:
            return {"answer": "Caso ainda nao possui decisao antifraude.", "case_id": str(case_id)}
        normalized_question = question.lower()
        if "por que" in normalized_question or "motivo" in normalized_question or "recus" in normalized_question:
            answer = self._explain_decision(decision.status, decision.reasons, decision.fraud_score)
        elif "score" in normalized_question or "breakdown" in normalized_question:
            answer = self._explain_score(decision)
        elif "liveness" in normalized_question or "vida" in normalized_question or "spoof" in normalized_question:
            answer = self._explain_liveness(decision)
        elif "fraude" in normalized_question or "fraud" in normalized_question:
            answer = self._explain_fraud_signals(decision)
        elif "compar" in normalized_question or "match" in normalized_question:
            answer = self._explain_match(decision)
        elif "embedding" in normalized_question or "proximo" in normalized_question:
            answer = self._explain_embeddings(record.subject_ref)
        elif "evento" in normalized_question or "pipeline" in normalized_question:
            answer = self._explain_events(case_id)
        else:
            answer = self._summary(decision.status, decision.fraud_score, decision.reasons)
        return {
            "case_id": str(case_id),
            "answer": answer,
            "decision": decision.model_dump(mode="json"),
            "events": self.audit.list_events(case_id),
        }

    def _explain_decision(
        self,
        status: DecisionStatus,
        reasons: list[str],
        fraud_score: float,
    ) -> str:
        reason_text = ", ".join(reasons)
        return f"A decisao foi {status.value} com score antifraude {fraud_score:.2f}. Principais fatores: {reason_text}."

    def _explain_embeddings(self, subject_ref: str) -> str:
        return f"A identidade foi tratada pelo identificador pseudonimizado {subject_ref}. Use busca vetorial para investigar correlacoes 1:N."

    def _explain_score(self, decision: FraudDecision) -> str:
        signals = sorted(decision.signals, key=lambda item: item.score * item.weight, reverse=True)
        lines = [
            f"{signal.code}: score {signal.score:.2f}, peso {signal.weight:.2f}"
            for signal in signals[:8]
        ]
        return (
            f"Score final {decision.fraud_score:.2f}, decisao {decision.status.value}. "
            f"Principais sinais: {'; '.join(lines) if lines else 'sem sinais relevantes'}."
        )

    def _explain_liveness(self, decision: FraudDecision) -> str:
        codes = {
            "liveness_face_missing",
            "spoof_blur_or_flat_texture",
            "spoof_low_texture_variance",
            "replay_attack_repeated_frame",
            "temporal_static_face",
            "temporal_identity_inconsistency",
            "deepfake_suspected",
        }
        signals = [signal for signal in decision.signals if signal.code in codes]
        if not signals:
            return "Nao houve sinal forte de liveness, spoofing, replay ou deepfake neste caso."
        details = "; ".join(f"{signal.code} ({signal.score:.2f})" for signal in signals)
        return f"Sinais de prova de vida e spoofing encontrados: {details}."

    def _explain_fraud_signals(self, decision: FraudDecision) -> str:
        if not decision.signals:
            return "Nenhum sinal antifraude relevante foi registrado."
        details = "; ".join(
            f"{signal.code}={signal.score:.2f}"
            for signal in sorted(decision.signals, key=lambda item: item.score, reverse=True)[:10]
        )
        return f"Sinais antifraude registrados: {details}."

    def _explain_match(self, decision: FraudDecision) -> str:
        if decision.face_match is None:
            return "Nao houve comparacao facial 1:1 registrada para este caso."
        match = decision.face_match
        status = "match confirmado" if match.matched else "identidade divergente"
        return (
            f"Comparacao facial: {status}. Similaridade {match.similarity:.4f}, "
            f"threshold {match.threshold:.2f}, candidato {match.candidate_ref}."
        )

    def _explain_events(self, case_id: UUID) -> str:
        total = len(self.audit.list_events(case_id))
        return f"O caso possui {total} evento(s) auditavel(is) no pipeline."

    def _summary(self, status: DecisionStatus, fraud_score: float, reasons: list[str]) -> str:
        return f"Status {status.value}, score {fraud_score:.2f}, razoes: {', '.join(reasons)}."
