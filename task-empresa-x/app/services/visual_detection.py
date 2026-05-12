from app.domain.models import DetectionResult


class VisualDetectionService:
    suspicious_labels = {"screen", "phone", "printed_photo", "multiple_faces"}

    def detect(self, payload: bytes) -> list[DetectionResult]:
        if not payload:
            return []
        base_confidence = min(max(len(payload) / 500_000, 0.3), 0.98)
        detections = [
            DetectionResult(
                label="face",
                confidence=round(base_confidence, 4),
                bbox=(64, 64, 320, 320),
                provider="opencv-yolo-adapter",
            )
        ]
        lowered = payload[:2048].lower()
        if b"phone" in lowered or b"screen" in lowered:
            detections.append(
                DetectionResult(
                    label="screen",
                    confidence=0.82,
                    bbox=(12, 20, 420, 460),
                    provider="yolo-adapter",
                )
            )
        if b"document" in lowered or b"doc" in lowered:
            detections.append(
                DetectionResult(
                    label="document",
                    confidence=0.88,
                    bbox=(24, 380, 560, 720),
                    provider="detectron2-adapter",
                )
            )
        return detections

    def fraud_signals(self, detections: list[DetectionResult]) -> dict[str, float]:
        labels = [item.label for item in detections]
        signals: dict[str, float] = {}
        if not labels.count("face"):
            signals["face_not_detected"] = 1.0
        if labels.count("face") > 1:
            signals["multiple_faces"] = 0.85
        if any(label in self.suspicious_labels for label in labels):
            signals["suspicious_object_in_scene"] = 0.8
        return signals
