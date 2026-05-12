from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.services.active_challenge import ActiveChallengeService, ActiveChallengeState
from app.services.llm_judge import LLMJudgeService
from app.services.passive_liveness import PassiveLivenessResult, PassiveLivenessService


@dataclass
class FaceGuardState:
    passive: PassiveLivenessResult | None = None
    active: ActiveChallengeState = field(default_factory=ActiveChallengeState)
    llm: dict[str, Any] = field(default_factory=dict)
    llm_ran: bool = False
    approved: bool = False
    failed: bool = False
    message: str = "Inicie a validação"
    last_frame: np.ndarray | None = None


class FaceGuardThreeLayerPipeline:
    def __init__(
        self,
        passive: PassiveLivenessService,
        active: ActiveChallengeService,
        llm: LLMJudgeService,
    ) -> None:
        self.passive = passive
        self.active = active
        self.llm = llm

    def process(self, frame: np.ndarray, state: FaceGuardState) -> FaceGuardState:
        state.last_frame = frame.copy()
        if state.passive is None:
            state.passive = self.passive.analyze(frame)
            if not state.passive.is_real:
                state.failed = True
                state.message = f"Passive liveness falhou com score {state.passive.score:.2f}"
                return state
            state.message = state.active.message
        if not state.active.active_ok and not state.failed:
            state.active = self.active.evaluate(frame, state.active)
            state.message = state.active.message
            if state.active.failed:
                state.failed = True
                return state
        if state.active.active_ok and not state.llm_ran and not state.failed:
            state.llm_ran = True
            state.llm = self.llm.judge(frame)
            if not self.llm.is_approved(state.llm):
                state.failed = True
                state.message = f"LLM judge recusou: {state.llm.get('reason', 'sem motivo')}"
                return state
        if state.passive and state.passive.is_real and state.active.active_ok and state.llm_ran:
            state.approved = self.llm.is_approved(state.llm)
            state.failed = not state.approved
            state.message = (
                "Identidade validada pelas 3 camadas"
                if state.approved
                else f"Validação rejeitada: {state.llm.get('reason', 'sem motivo')}"
            )
        return state

    def response(self, state: FaceGuardState) -> dict[str, Any]:
        passive = state.passive
        current_challenge = state.active.current_challenge
        return {
            "approved": state.approved,
            "failed": state.failed,
            "message": state.message,
            "progress": self._progress(state),
            "passive": {
                "ok": passive.is_real if passive else False,
                "score": passive.score if passive else 0.0,
                "threshold": self.passive.threshold,
                "methods": [
                    {
                        "method": method.method,
                        "is_real": method.is_real,
                        "score": method.score,
                        "details": method.details,
                    }
                    for method in passive.methods
                ]
                if passive
                else [],
            },
            "active": {
                "ok": state.active.active_ok,
                "failed": state.active.failed,
                "current_challenge": current_challenge.value if current_challenge else None,
                "message": state.active.message,
                "done": [challenge.value for challenge in state.active.challenges_done],
                "total": 4,
                "telemetry": state.active.telemetry,
            },
            "llm": state.llm
            or {
                "approved": False,
                "provider": "pending",
                "confidence": 0.0,
                "reason": "aguardando desafios ativos",
            },
        }

    def _progress(self, state: FaceGuardState) -> float:
        passive_progress = 0.33 if state.passive and state.passive.is_real else 0.0
        active_progress = 0.33 * state.active.progress()
        llm_progress = 0.34 if state.llm_ran else 0.0
        return round(min(passive_progress + active_progress + llm_progress, 1.0), 4)
