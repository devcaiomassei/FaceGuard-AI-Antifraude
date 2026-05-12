from app.core.config import Settings
from app.domain.models import CaseRecord, ConsentRecord, EvidenceMetadata, EvidenceType, ProcessingMode
from app.domain.privacy import PrivacyGuard
from app.services.antifraud import AntifraudEngine
from app.services.audit import AuditTrail
from app.services.biometrics import FaceEmbeddingService
from app.services.liveness import LivenessService
from app.services.preprocessing import ImagePreprocessingService
from app.storage.case_store import InMemoryCaseStore
from app.storage.vector_store import InMemoryVectorStore


class OfflineValidationPipeline:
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

    async def process(
        self,
        payload: bytes,
        media_type: str,
        evidence_type: EvidenceType,
        consent: ConsentRecord,
        reference_subject_id: str | None = None,
    ) -> CaseRecord:
        self.privacy.require_consent(consent)
        subject_ref = self.privacy.pseudonymize(consent.data_subject_id)
        evidence = EvidenceMetadata(
            evidence_type=evidence_type,
            media_type=media_type,
            sha256=self.privacy.sha256(payload),
            size_bytes=len(payload),
        )
        record = CaseRecord(
            subject_ref=subject_ref,
            mode=ProcessingMode.offline,
            consent=consent,
            evidences=[evidence],
        )
        preprocessing = self.preprocessing.normalize(payload)
        embedding = self.embeddings.extract(preprocessing.payload, subject_ref)
        candidate_ref = self.privacy.pseudonymize(reference_subject_id) if reference_subject_id else subject_ref
        face_match = self.vector_store.compare_one_to_one(
            embedding.vector,
            candidate_ref,
            self.settings.face_match_threshold,
        )
        liveness_signals = self.liveness.evaluate_image(preprocessing, payload)
        decision = self.antifraud.evaluate(
            record.case_id,
            evidence,
            preprocessing.payload,
            face_match,
            preprocessing,
            liveness_signals,
        )
        self.vector_store.add(embedding)
        record.decision = decision
        self.case_store.save(record)
        self.audit.record(
            record.case_id,
            "preprocessing_completed",
            {
                "operations": preprocessing.operations,
                "quality": preprocessing.quality,
                "face_bbox": preprocessing.face_bbox,
            },
        )
        self.audit.record(record.case_id, "offline_validation_completed", decision.model_dump(mode="json"))
        return record
