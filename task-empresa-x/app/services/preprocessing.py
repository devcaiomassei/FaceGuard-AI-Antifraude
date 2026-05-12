from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PreprocessingResult:
    payload: bytes
    width: int | None
    height: int | None
    face_bbox: tuple[int, int, int, int] | None
    quality: dict[str, float]
    operations: list[str]


class ImagePreprocessingService:
    def normalize(self, payload: bytes) -> PreprocessingResult:
        cv2 = self._cv2()
        if cv2 is None or not payload:
            return self._fallback(payload)
        array = np.frombuffer(payload, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            return self._fallback(payload)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        normalized = self._normalize_lighting(cv2, image)
        normalized_gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(normalized_gray, None, 10, 7, 21)
        face_bbox = self._detect_face(cv2, denoised)
        processed = self._crop_face(normalized, face_bbox) if face_bbox else normalized
        processed = cv2.resize(processed, (224, 224), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", processed, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return self._fallback(payload)
        height, width = image.shape[:2]
        return PreprocessingResult(
            payload=encoded.tobytes(),
            width=width,
            height=height,
            face_bbox=face_bbox,
            quality=self._quality(cv2, gray),
            operations=["decode", "gray", "clahe_lighting", "denoise", "face_align_roi", "resize"],
        )

    def _detect_face(self, cv2: object, gray: np.ndarray) -> tuple[int, int, int, int] | None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(cascade_path)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            return None
        x, y, width, height = max(faces, key=lambda item: item[2] * item[3])
        return int(x), int(y), int(width), int(height)

    def _crop_face(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        padding: float = 0.25,
    ) -> np.ndarray:
        x, y, width, height = bbox
        pad_x = int(width * padding)
        pad_y = int(height * padding)
        start_x = max(x - pad_x, 0)
        start_y = max(y - pad_y, 0)
        end_x = min(x + width + pad_x, image.shape[1])
        end_y = min(y + height + pad_y, image.shape[0])
        return image[start_y:end_y, start_x:end_x]

    def _normalize_lighting(self, cv2: object, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lightness = clahe.apply(lightness)
        return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)

    def _quality(self, cv2: object, gray: np.ndarray) -> dict[str, float]:
        contrast = float(np.std(gray) / 128.0)
        brightness = float(np.mean(gray) / 255.0)
        sharpness = float(np.var(np.diff(gray.astype(np.float32), axis=0)) / 1000.0)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return {
            "contrast": round(min(max(contrast, 0.0), 1.0), 4),
            "brightness": round(min(max(brightness, 0.0), 1.0), 4),
            "sharpness": round(min(max(sharpness, 0.0), 1.0), 4),
            "blur": round(min(max(blur / 500.0, 0.0), 1.0), 4),
        }

    def _fallback(self, payload: bytes) -> PreprocessingResult:
        return PreprocessingResult(
            payload=payload,
            width=None,
            height=None,
            face_bbox=None,
            quality={"contrast": 0.0, "brightness": 0.0, "sharpness": 0.0, "blur": 0.0},
            operations=["raw_fallback"],
        )

    def _cv2(self) -> object | None:
        try:
            import cv2
        except ImportError:
            return None
        return cv2
