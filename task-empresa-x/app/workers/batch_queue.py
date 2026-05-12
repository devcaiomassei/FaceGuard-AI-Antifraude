import asyncio
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID, uuid4

from app.domain.models import CaseRecord, ConsentRecord, EvidenceType
from app.pipelines.offline import OfflineValidationPipeline


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


@dataclass
class BatchJob:
    job_id: UUID
    status: JobStatus
    case_id: UUID | None = None
    error: str | None = None


class BatchValidationQueue:
    def __init__(self, pipeline: OfflineValidationPipeline) -> None:
        self.pipeline = pipeline
        self._jobs: dict[UUID, BatchJob] = {}

    def enqueue(
        self,
        payload: bytes,
        media_type: str,
        evidence_type: EvidenceType,
        consent: ConsentRecord,
        reference_subject_id: str | None = None,
    ) -> BatchJob:
        job = BatchJob(job_id=uuid4(), status=JobStatus.queued)
        self._jobs[job.job_id] = job
        asyncio.create_task(
            self._run(job, payload, media_type, evidence_type, consent, reference_subject_id)
        )
        return job

    def get(self, job_id: UUID) -> BatchJob | None:
        return self._jobs.get(job_id)

    def list(self) -> list[BatchJob]:
        return list(self._jobs.values())

    async def _run(
        self,
        job: BatchJob,
        payload: bytes,
        media_type: str,
        evidence_type: EvidenceType,
        consent: ConsentRecord,
        reference_subject_id: str | None,
    ) -> None:
        job.status = JobStatus.running
        try:
            record: CaseRecord = await self.pipeline.process(
                payload=payload,
                media_type=media_type,
                evidence_type=evidence_type,
                consent=consent,
                reference_subject_id=reference_subject_id,
            )
            job.case_id = record.case_id
            job.status = JobStatus.completed
        except Exception as exc:
            job.status = JobStatus.failed
            job.error = str(exc)
