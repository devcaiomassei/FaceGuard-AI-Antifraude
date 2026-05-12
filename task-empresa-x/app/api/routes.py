import json
import math
import time
from collections.abc import AsyncIterator
from uuid import UUID

from fastapi import APIRouter, Depends, File, UploadFile, WebSocket, WebSocketDisconnect

from app.api.schemas import (
    ChatRequest,
    EmbeddingCompareRequest,
    OfflineValidationRequest,
    VectorSearchRequest,
)
from app.core.container import Container, get_container
from app.domain.models import ConsentRecord

router = APIRouter()


@router.get("/health")
async def health(container: Container = Depends(get_container)) -> dict[str, str]:
    return {
        "status": "ok",
        "environment": container.settings.environment,
        "model_version": container.settings.model_version,
    }


@router.post("/validations/offline")
async def validate_offline(
    metadata: str,
    file: UploadFile = File(...),
    container: Container = Depends(get_container),
) -> dict[str, object]:
    started_at = time.perf_counter()
    request = OfflineValidationRequest.model_validate(json.loads(metadata))
    payload = await file.read()
    record = await container.offline_pipeline.process(
        payload=payload,
        media_type=request.media_type,
        evidence_type=request.evidence_type,
        consent=request.consent,
        reference_subject_id=request.reference_subject_id,
    )
    if record.decision is not None:
        container.metrics.record(
            "validate_offline",
            (time.perf_counter() - started_at) * 1000,
            record.decision.status.value,
        )
    return record.model_dump(mode="json")


@router.post("/validations/offline/jobs")
async def enqueue_offline_validation(
    metadata: str,
    file: UploadFile = File(...),
    container: Container = Depends(get_container),
) -> dict[str, object]:
    started_at = time.perf_counter()
    request = OfflineValidationRequest.model_validate(json.loads(metadata))
    payload = await file.read()
    job = container.batch_queue.enqueue(
        payload=payload,
        media_type=request.media_type,
        evidence_type=request.evidence_type,
        consent=request.consent,
        reference_subject_id=request.reference_subject_id,
    )
    container.metrics.record("enqueue_offline_job", (time.perf_counter() - started_at) * 1000, "queued")
    return {"job_id": str(job.job_id), "status": job.status.value}


@router.post("/validations/offline/batch")
async def validate_offline_batch(
    metadata: str,
    files: list[UploadFile] = File(...),
    container: Container = Depends(get_container),
) -> dict[str, object]:
    request = OfflineValidationRequest.model_validate(json.loads(metadata))
    results: list[dict[str, object]] = []
    for file in files:
        started_at = time.perf_counter()
        payload = await file.read()
        try:
            record = await container.offline_pipeline.process(
                payload=payload,
                media_type=request.media_type,
                evidence_type=request.evidence_type,
                consent=request.consent,
                reference_subject_id=request.reference_subject_id,
            )
            decision = record.decision.status.value if record.decision else "unknown"
            container.metrics.record(
                "validate_offline_batch",
                (time.perf_counter() - started_at) * 1000,
                decision,
            )
            results.append({"filename": file.filename, "result": record.model_dump(mode="json")})
        except Exception as exc:
            container.metrics.record(
                "validate_offline_batch",
                (time.perf_counter() - started_at) * 1000,
                "failed",
            )
            results.append({"filename": file.filename, "error": str(exc)})
    return {"total": len(files), "results": results}


@router.websocket("/validations/realtime")
async def validate_realtime(
    websocket: WebSocket,
    container: Container = Depends(get_container),
) -> None:
    await websocket.accept()
    try:
        consent = ConsentRecord.model_validate_json(await websocket.receive_text())
        async for event in container.realtime_pipeline.stream(_frames(websocket), consent):
            await websocket.send_json(event)
    except WebSocketDisconnect:
        return


@router.get("/cases")
async def list_cases(container: Container = Depends(get_container)) -> list[dict[str, object]]:
    return [record.model_dump(mode="json") for record in container.case_store.list()]


@router.get("/jobs")
async def list_jobs(container: Container = Depends(get_container)) -> list[dict[str, object]]:
    return [
        {
            "job_id": str(job.job_id),
            "status": job.status.value,
            "case_id": str(job.case_id) if job.case_id else None,
            "error": job.error,
        }
        for job in container.batch_queue.list()
    ]


@router.get("/jobs/{job_id}")
async def get_job(job_id: UUID, container: Container = Depends(get_container)) -> dict[str, object]:
    job = container.batch_queue.get(job_id)
    if job is None:
        return {"error": "job_not_found"}
    return {
        "job_id": str(job.job_id),
        "status": job.status.value,
        "case_id": str(job.case_id) if job.case_id else None,
        "error": job.error,
    }


@router.get("/cases/{case_id}")
async def get_case(case_id: UUID, container: Container = Depends(get_container)) -> dict[str, object]:
    record = container.case_store.get(case_id)
    if record is None:
        return {"error": "case_not_found"}
    return record.model_dump(mode="json")


@router.post("/vectors/search")
async def search_vectors(
    request: VectorSearchRequest,
    container: Container = Depends(get_container),
) -> list[dict[str, object]]:
    return [
        item.model_dump(mode="json")
        for item in container.vector_store.search(request.vector, request.threshold, request.limit)
    ]


@router.post("/embeddings/generate")
async def generate_embedding(
    metadata: str,
    file: UploadFile = File(...),
    container: Container = Depends(get_container),
) -> dict[str, object]:
    request = OfflineValidationRequest.model_validate(json.loads(metadata))
    container.privacy.require_consent(request.consent)
    payload = await file.read()
    preprocessing = container.preprocessing.normalize(payload)
    subject_ref = container.privacy.pseudonymize(request.consent.data_subject_id)
    embedding = container.embeddings.extract(preprocessing.payload, subject_ref)
    return {
        "subject_ref": subject_ref,
        "embedding": embedding.vector,
        "dimensions": len(embedding.vector),
        "model_version": embedding.model_version,
        "preprocessing": {
            "operations": preprocessing.operations,
            "quality": preprocessing.quality,
            "face_bbox": preprocessing.face_bbox,
        },
    }


@router.post("/embeddings/compare")
async def compare_embeddings(request: EmbeddingCompareRequest) -> dict[str, object]:
    if len(request.embedding_a) != len(request.embedding_b):
        return {"error": "embedding_dimension_mismatch"}
    dot = sum(a * b for a, b in zip(request.embedding_a, request.embedding_b, strict=True))
    norm_a = math.sqrt(sum(value * value for value in request.embedding_a))
    norm_b = math.sqrt(sum(value * value for value in request.embedding_b))
    similarity = dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
    return {
        "cosine_similarity": round(similarity, 6),
        "threshold": request.threshold,
        "match": similarity >= request.threshold,
    }


@router.post("/chat")
async def chat(
    request: ChatRequest,
    container: Container = Depends(get_container),
) -> dict[str, object]:
    started_at = time.perf_counter()
    response = container.chat.answer(request.case_id, request.question)
    container.metrics.record("chat", (time.perf_counter() - started_at) * 1000, "answered")
    return response


@router.get("/metrics")
async def metrics(container: Container = Depends(get_container)) -> dict[str, object]:
    return container.metrics.summary()


async def _frames(websocket: WebSocket) -> AsyncIterator[bytes]:
    while True:
        yield await websocket.receive_bytes()
