import asyncio

from app.core.container import Container
from app.domain.models import ConsentRecord, EvidenceType
from app.workers.batch_queue import JobStatus


def test_batch_queue_completes_offline_job() -> None:
    job = asyncio.run(_run_job())
    assert job.status == JobStatus.completed
    assert job.case_id is not None


async def _run_job() -> object:
    container = Container()
    consent = ConsentRecord(
        accepted=True,
        purpose="validacao biometrica antifraude",
        data_subject_id="cliente-job",
    )
    job = container.batch_queue.enqueue(
        payload=b"frame-document",
        media_type="image/jpeg",
        evidence_type=EvidenceType.selfie,
        consent=consent,
    )
    for _ in range(20):
        if job.status in {JobStatus.completed, JobStatus.failed}:
            break
        await asyncio.sleep(0.01)
    return job
