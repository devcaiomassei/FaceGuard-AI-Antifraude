from uuid import UUID

from app.domain.models import CaseRecord


class InMemoryCaseStore:
    def __init__(self) -> None:
        self._cases: dict[UUID, CaseRecord] = {}

    def save(self, record: CaseRecord) -> CaseRecord:
        self._cases[record.case_id] = record
        return record

    def get(self, case_id: UUID) -> CaseRecord | None:
        return self._cases.get(case_id)

    def list(self) -> list[CaseRecord]:
        return sorted(self._cases.values(), key=lambda item: item.created_at, reverse=True)
