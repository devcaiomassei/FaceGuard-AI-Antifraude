import asyncio

import pytest

from app.core.container import Container
from app.domain.models import ConsentRecord, EvidenceType
from app.domain.privacy import PrivacyGuard, PrivacyViolation


def test_privacy_guard_requires_consent() -> None:
    guard = PrivacyGuard()
    consent = ConsentRecord(
        accepted=False,
        purpose="validacao biometrica antifraude",
        data_subject_id="cliente-1",
    )
    with pytest.raises(PrivacyViolation):
        guard.require_consent(consent)


def test_pseudonymization_is_stable_and_non_reversible() -> None:
    guard = PrivacyGuard(secret="secret")
    first = guard.pseudonymize("cliente-1")
    second = guard.pseudonymize("cliente-1")
    assert first == second
    assert "cliente-1" not in first


def test_offline_pipeline_generates_auditable_decision() -> None:
    record, audit_events = asyncio.run(_process_offline_case())
    assert record.decision is not None
    assert record.subject_ref.startswith("sub_")
    assert audit_events


async def _process_offline_case() -> tuple[object, list[dict[str, object]]]:
    container = Container()
    consent = ConsentRecord(
        accepted=True,
        purpose="validacao biometrica antifraude",
        data_subject_id="cliente-1",
    )
    record = await container.offline_pipeline.process(
        payload=b"fake-image-bytes-document",
        media_type="image/jpeg",
        evidence_type=EvidenceType.selfie,
        consent=consent,
    )
    return record, container.audit.list_events(record.case_id)


def test_vector_search_returns_match_for_same_embedding() -> None:
    container = Container()
    subject_ref = container.privacy.pseudonymize("cliente-2")
    embedding = container.embeddings.extract(b"payload", subject_ref)
    container.vector_store.add(embedding)
    results = container.vector_store.search(embedding.vector, threshold=0.9)
    assert results[0].candidate_ref == subject_ref
    assert results[0].matched is True
