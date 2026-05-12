import math
from collections import defaultdict

from app.domain.models import BiometricEmbedding, FaceMatchResult


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._vectors: dict[str, list[BiometricEmbedding]] = defaultdict(list)

    def add(self, embedding: BiometricEmbedding) -> None:
        self._vectors[embedding.subject_ref].append(embedding)

    def compare_one_to_one(
        self,
        probe: list[float],
        candidate_ref: str,
        threshold: float,
    ) -> FaceMatchResult:
        candidates = self._vectors.get(candidate_ref, [])
        similarity = max((self._cosine(probe, item.vector) for item in candidates), default=0.0)
        return FaceMatchResult(
            candidate_ref=candidate_ref,
            similarity=round(similarity, 4),
            threshold=threshold,
            matched=similarity >= threshold,
        )

    def search(self, probe: list[float], threshold: float, limit: int = 10) -> list[FaceMatchResult]:
        results = [
            FaceMatchResult(
                candidate_ref=subject_ref,
                similarity=round(max(self._cosine(probe, item.vector) for item in embeddings), 4),
                threshold=threshold,
                matched=max(self._cosine(probe, item.vector) for item in embeddings) >= threshold,
            )
            for subject_ref, embeddings in self._vectors.items()
            if embeddings
        ]
        return sorted(results, key=lambda item: item.similarity, reverse=True)[:limit]

    def cluster_suspicious(self, probe: list[float], threshold: float = 0.85) -> list[str]:
        return [match.candidate_ref for match in self.search(probe, threshold) if match.matched]

    def _cosine(self, left: list[float], right: list[float]) -> float:
        if len(left) != len(right) or not left:
            return 0.0
        dot = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return dot / (left_norm * right_norm)
