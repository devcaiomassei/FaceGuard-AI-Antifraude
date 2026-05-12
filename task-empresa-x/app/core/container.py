from functools import lru_cache

from app.core.config import get_settings
from app.domain.privacy import PrivacyGuard
from app.observability.metrics import MetricsRegistry
from app.pipelines.offline import OfflineValidationPipeline
from app.pipelines.realtime import RealtimeValidationPipeline
from app.services.antifraud import AntifraudEngine
from app.services.audit import AuditTrail
from app.services.biometrics import EvidenceClassifier, FaceEmbeddingService
from app.services.chat import CaseChatService
from app.services.active_challenge import ActiveChallengeService
from app.services.faceguard_pipeline import FaceGuardThreeLayerPipeline
from app.services.liveness import LivenessService
from app.services.llm_judge import LLMJudgeService
from app.services.passive_liveness import PassiveLivenessService
from app.services.preprocessing import ImagePreprocessingService
from app.services.visual_detection import VisualDetectionService
from app.storage.case_store import InMemoryCaseStore
from app.storage.vector_store import InMemoryVectorStore
from app.workers.batch_queue import BatchValidationQueue


class Container:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.privacy = PrivacyGuard()
        self.vector_store = InMemoryVectorStore()
        self.case_store = InMemoryCaseStore()
        self.audit = AuditTrail()
        self.metrics = MetricsRegistry()
        self.embeddings = FaceEmbeddingService(self.settings)
        self.preprocessing = ImagePreprocessingService()
        self.liveness = LivenessService()
        self.passive_liveness = PassiveLivenessService()
        self.active_challenge = ActiveChallengeService()
        self.llm_judge = LLMJudgeService()
        self.faceguard_pipeline = FaceGuardThreeLayerPipeline(
            self.passive_liveness,
            self.active_challenge,
            self.llm_judge,
        )
        self.visual_detection = VisualDetectionService()
        self.evidence_classifier = EvidenceClassifier()
        self.antifraud = AntifraudEngine(
            self.settings,
            self.visual_detection,
            self.evidence_classifier,
        )
        self.offline_pipeline = OfflineValidationPipeline(
            self.settings,
            self.privacy,
            self.embeddings,
            self.vector_store,
            self.case_store,
            self.antifraud,
            self.audit,
            self.preprocessing,
            self.liveness,
        )
        self.realtime_pipeline = RealtimeValidationPipeline(
            self.settings,
            self.privacy,
            self.embeddings,
            self.vector_store,
            self.case_store,
            self.antifraud,
            self.audit,
            self.preprocessing,
            self.liveness,
            self.faceguard_pipeline,
        )
        self.chat = CaseChatService(self.case_store, self.audit, self.vector_store)
        self.batch_queue = BatchValidationQueue(self.offline_pipeline)


@lru_cache
def get_container() -> Container:
    return Container()
