from dataclasses import dataclass
from typing import Any

from app.domain.models import DetectionResult
from app.providers.deep_learning import MissingModelDependency


@dataclass(frozen=True)
class VisionModelConfig:
    yolo_weights: str = "yolov8n.pt"
    detectron_config: str | None = None
    detectron_weights: str | None = None
    confidence_threshold: float = 0.5


class YOLODetector:
    def __init__(self, config: VisionModelConfig) -> None:
        self.config = config
        self._model: Any | None = None

    def detect(self, payload: bytes) -> list[DetectionResult]:
        model = self._load_model()
        cv2 = self._cv2()
        image = self._decode(cv2, payload)
        if image is None:
            return []
        results = model.predict(image, verbose=False, conf=self.config.confidence_threshold)
        detections: list[DetectionResult] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                cls = int(box.cls[0])
                x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
                detections.append(
                    DetectionResult(
                        label=str(names.get(cls, cls)),
                        confidence=float(box.conf[0]),
                        bbox=(x1, y1, x2 - x1, y2 - y1),
                        provider="yolo",
                    )
                )
        return detections

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise MissingModelDependency("Instale o extra ml para usar YOLO.") from exc
        self._model = YOLO(self.config.yolo_weights)
        return self._model

    def _cv2(self) -> Any:
        try:
            import cv2
        except ImportError as exc:
            raise MissingModelDependency("Instale OpenCV para usar YOLO com bytes de imagem.") from exc
        return cv2

    def _decode(self, cv2: Any, payload: bytes) -> Any:
        import numpy as np

        array = np.frombuffer(payload, dtype=np.uint8)
        return cv2.imdecode(array, cv2.IMREAD_COLOR)


class Detectron2Segmenter:
    def __init__(self, config: VisionModelConfig) -> None:
        self.config = config
        self._predictor: Any | None = None

    def detect(self, payload: bytes) -> list[DetectionResult]:
        predictor = self._load_predictor()
        cv2 = self._cv2()
        image = self._decode(cv2, payload)
        if image is None:
            return []
        outputs = predictor(image)
        instances = outputs["instances"].to("cpu")
        detections: list[DetectionResult] = []
        for index, score in enumerate(instances.scores.tolist()):
            if score < self.config.confidence_threshold:
                continue
            x1, y1, x2, y2 = [int(value) for value in instances.pred_boxes.tensor[index].tolist()]
            detections.append(
                DetectionResult(
                    label=f"class_{int(instances.pred_classes[index])}",
                    confidence=float(score),
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                    provider="detectron2",
                )
            )
        return detections

    def _load_predictor(self) -> Any:
        if self._predictor is not None:
            return self._predictor
        if not self.config.detectron_config or not self.config.detectron_weights:
            raise MissingModelDependency("Configure pesos e config Detectron2 para segmentacao.")
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
        except ImportError as exc:
            raise MissingModelDependency("Instale Detectron2 para usar segmentacao.") from exc
        cfg = get_cfg()
        cfg.merge_from_file(self.config.detectron_config)
        cfg.MODEL.WEIGHTS = self.config.detectron_weights
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.config.confidence_threshold
        self._predictor = DefaultPredictor(cfg)
        return self._predictor

    def _cv2(self) -> Any:
        try:
            import cv2
        except ImportError as exc:
            raise MissingModelDependency("Instale OpenCV para usar Detectron2 com bytes de imagem.") from exc
        return cv2

    def _decode(self, cv2: Any, payload: bytes) -> Any:
        import numpy as np

        array = np.frombuffer(payload, dtype=np.uint8)
        return cv2.imdecode(array, cv2.IMREAD_COLOR)
