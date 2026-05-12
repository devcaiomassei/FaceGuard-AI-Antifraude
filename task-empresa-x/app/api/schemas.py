from uuid import UUID

from pydantic import BaseModel, Field

from app.domain.models import ConsentRecord, EvidenceType


class OfflineValidationRequest(BaseModel):
    evidence_type: EvidenceType = EvidenceType.selfie
    media_type: str = "image/jpeg"
    consent: ConsentRecord
    reference_subject_id: str | None = None


class ChatRequest(BaseModel):
    case_id: UUID
    question: str = Field(min_length=3, max_length=500)


class VectorSearchRequest(BaseModel):
    vector: list[float] = Field(min_length=1)
    threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    limit: int = Field(default=10, ge=1, le=100)


class EmbeddingCompareRequest(BaseModel):
    embedding_a: list[float] = Field(min_length=1)
    embedding_b: list[float] = Field(min_length=1)
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)
