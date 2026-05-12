from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class MetricPoint:
    name: str
    value: float
    labels: dict[str, str]


class MetricsRegistry:
    def __init__(self) -> None:
        self._points: dict[str, list[MetricPoint]] = defaultdict(list)
        self._latencies: dict[str, list[float]] = defaultdict(list)
        self._decisions: dict[str, int] = defaultdict(int)

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        point = MetricPoint(name=name, value=value, labels=labels or {})
        self._points[name].append(point)

    def snapshot(self) -> dict[str, list[dict[str, object]]]:
        return {
            name: [
                {
                    "name": point.name,
                    "value": point.value,
                    "labels": point.labels,
                }
                for point in points
            ]
            for name, points in self._points.items()
        }

    def record(self, operation: str, latency_ms: float, decision: str) -> None:
        self._latencies[operation].append(latency_ms)
        self._decisions[f"{operation}_{decision}"] += 1
        self.observe(
            "pipeline_latency_ms",
            latency_ms,
            {"operation": operation, "decision": decision},
        )

    def summary(self) -> dict[str, object]:
        latency = {
            operation: self._latency_summary(values)
            for operation, values in self._latencies.items()
            if values
        }
        return {
            "latency": latency,
            "decisions": dict(self._decisions),
            "points": self.snapshot(),
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def _latency_summary(self, values: list[float]) -> dict[str, float | int]:
        ordered = sorted(values)
        p95_index = min(int(len(ordered) * 0.95), len(ordered) - 1)
        return {
            "count": len(ordered),
            "avg_ms": round(sum(ordered) / len(ordered), 2),
            "min_ms": round(ordered[0], 2),
            "max_ms": round(ordered[-1], 2),
            "p95_ms": round(ordered[p95_index], 2),
        }
