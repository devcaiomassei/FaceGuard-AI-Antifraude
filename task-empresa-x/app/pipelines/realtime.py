from collections.abc import AsyncIterator

from app.core.config import Settings
from app.domain.models import ConsentRecord, EvidenceMetadata, EvidenceType, ProcessingMode
from app.domain.privacy import PrivacyGuard
from app.services.antifraud import AntifraudEngine
from app.services.audit import AuditTrail
from app.services.biometrics import FaceEmbeddingService
from app.services.faceguard_pipeline import FaceGuardState, FaceGuardThreeLayerPipeline
from app.services.liveness import LivenessService
from app.services.preprocessing import ImagePreprocessingService
from app.storage.case_store import InMemoryCaseStore
from app.storage.vector_store import InMemoryVectorStore


class RealtimeValidationPipeline:
    def __init__(
        self,
        settings: Settings,
        privacy: PrivacyGuard,
        embeddings: FaceEmbeddingService,
        vector_store: InMemoryVectorStore,
        case_store: InMemoryCaseStore,
        antifraud: AntifraudEngine,
        audit: AuditTrail,
        preprocessing: ImagePreprocessingService,
        liveness: LivenessService,
        faceguard_pipeline: FaceGuardThreeLayerPipeline,
    ) -> None:
        self.settings = settings
        self.privacy = privacy
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.case_store = case_store
        self.antifraud = antifraud
        self.audit = audit
        self.preprocessing = preprocessing
        self.liveness = liveness
        self.faceguard_pipeline = faceguard_pipeline

    async def stream(
        self,
        frames: AsyncIterator[bytes],
        consent: ConsentRecord,
    ) -> AsyncIterator[dict[str, object]]:
        self.privacy.require_consent(consent)
        subject_ref = self.privacy.pseudonymize(consent.data_subject_id)
        index = 0
        previous_embedding: list[float] | None = None
        seen_hashes: set[str] = set()
        faceguard_state = FaceGuardState()
        async for frame in frames:
            frame_hash = self.privacy.sha256(frame)
            evidence = EvidenceMetadata(
                evidence_type=EvidenceType.frame,
                media_type="image/jpeg",
                sha256=frame_hash,
                size_bytes=len(frame),
                source="websocket",
            )
            preprocessing = self.preprocessing.normalize(frame)
            faceguard_frame = self._decode_frame(preprocessing.payload)
            if faceguard_frame is None:
                faceguard_frame = self._decode_frame(frame)
            if faceguard_frame is not None:
                faceguard_state = self.faceguard_pipeline.process(faceguard_frame, faceguard_state)
            faceguard = self.faceguard_pipeline.response(faceguard_state)
            embedding = self.embeddings.extract(preprocessing.payload, subject_ref)
            face_match = self.vector_store.compare_one_to_one(
                embedding.vector,
                subject_ref,
                self.settings.face_match_threshold,
            )
            liveness_signals = [
                *self.liveness.evaluate_image(preprocessing, frame),
                *self.liveness.evaluate_temporal(
                    embedding.vector,
                    previous_embedding,
                    frame_hash in seen_hashes,
                ),
            ]
            liveness_signals.extend(self._faceguard_signals(faceguard))
            decision = self.antifraud.evaluate(
                evidence.evidence_id,
                evidence,
                preprocessing.payload,
                face_match,
                preprocessing,
                liveness_signals,
            )
            self.vector_store.add(embedding)
            seen_hashes.add(frame_hash)
            previous_embedding = embedding.vector
            self.audit.record(
                evidence.evidence_id,
                "realtime_frame_evaluated",
                {
                    "decision": decision.model_dump(mode="json"),
                    "preprocessing": {
                        "operations": preprocessing.operations,
                        "quality": preprocessing.quality,
                        "face_bbox": preprocessing.face_bbox,
                    },
                    "faceguard": faceguard,
                },
            )
            yield {
                "frame_index": index,
                "mode": ProcessingMode.realtime,
                "subject_ref": subject_ref,
                "preprocessing": {
                    "operations": preprocessing.operations,
                    "quality": preprocessing.quality,
                    "face_bbox": preprocessing.face_bbox,
                },
                "faceguard": faceguard,
                "decision": decision.model_dump(mode="json"),
            }
            index += 1

    def _decode_frame(self, payload: bytes) -> object | None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            return None
        array = np.frombuffer(payload, dtype=np.uint8)
        return cv2.imdecode(array, cv2.IMREAD_COLOR)

    def _faceguard_signals(self, faceguard: dict[str, object]) -> list[object]:
        from app.domain.models import FraudSignal

        signals: list[FraudSignal] = []
        passive = faceguard.get("passive", {})
        active = faceguard.get("active", {})
        llm = faceguard.get("llm", {})
        if isinstance(passive, dict) and not passive.get("ok", False):
            signals.append(FraudSignal(code="passive_liveness_failed", score=0.95, weight=1.0))
        if isinstance(active, dict) and active.get("failed", False):
            signals.append(FraudSignal(code="active_challenge_failed", score=0.9, weight=1.0))
        if isinstance(llm, dict) and llm.get("approved") is False and llm.get("provider") != "pending":
            signals.append(FraudSignal(code="llm_judge_rejected", score=0.92, weight=1.0))
        return signals
