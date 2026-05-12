from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ProcessingMode(StrEnum):
    realtime = "realtime"
    offline = "offline"


class DecisionStatus(StrEnum):
    approved = "approved"
    rejected = "rejected"
    review = "review"


class EvidenceType(StrEnum):
    selfie = "selfie"
    document = "document"
    video = "video"
    frame = "frame"


class ConsentRecord(BaseModel):
    accepted: bool
    purpose: str
    legal_basis: str = "consentimento"
    data_subject_id: str
    accepted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceMetadata(BaseModel):
    evidence_id: UUID = Field(default_factory=uuid4)
    evidence_type: EvidenceType
    media_type: str
    sha256: str
    size_bytes: int
    captured_at: datetime | None = None
    source: str = "upload"


class BiometricEmbedding(BaseModel):
    subject_ref: str
    vector: list[float]
    model_version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DetectionResult(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[int, int, int, int]
    provider: str


class FaceMatchResult(BaseModel):
    candidate_ref: str
    similarity: float = Field(ge=-1.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    matched: bool


class FraudSignal(BaseModel):
    code: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    evidence: dict[str, Any] = Field(default_factory=dict)


class FraudDecision(BaseModel):
    case_id: UUID
    status: DecisionStatus
    fraud_score: float = Field(ge=0.0, le=1.0)
    face_match: FaceMatchResult | None = None
    signals: list[FraudSignal]
    reasons: list[str]
    model_version: str
    processed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CaseRecord(BaseModel):
    case_id: UUID = Field(default_factory=uuid4)
    subject_ref: str
    mode: ProcessingMode
    consent: ConsentRecord
    evidences: list[EvidenceMetadata]
    decision: FraudDecision | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
