from collections import defaultdict
from datetime import UTC, datetime
from typing import Any
from uuid import UUID


class AuditTrail:
    def __init__(self) -> None:
        self._events: dict[UUID, list[dict[str, Any]]] = defaultdict(list)

    def record(self, case_id: UUID, event_type: str, payload: dict[str, Any]) -> None:
        self._events[case_id].append(
            {
                "event_type": event_type,
                "payload": payload,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

    def list_events(self, case_id: UUID) -> list[dict[str, Any]]:
        return list(self._events.get(case_id, []))
