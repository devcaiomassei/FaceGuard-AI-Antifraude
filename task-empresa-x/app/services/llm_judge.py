import base64
import json
import os
from typing import Any

import numpy as np


SYSTEM_PROMPT = (
    "Você é um sistema especializado em validação biométrica e detecção de fraude. "
    "Analise o frame recebido e responda somente com JSON válido, sem markdown."
)

USER_PROMPT = """
Analise este frame de câmera para validação de identidade.
Responda exclusivamente neste formato JSON:
{
  "is_real_person": true,
  "is_deepfake": false,
  "is_printed_photo": false,
  "is_screen_replay": false,
  "face_visible": true,
  "face_centered": true,
  "lighting_ok": true,
  "multiple_faces": false,
  "suspicious_objects": false,
  "confidence": 0.0,
  "reason": "motivo resumido em português"
}
"""


class LLMJudgeService:
    threshold = 0.75

    def __init__(self) -> None:
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    def judge(self, frame: np.ndarray) -> dict[str, Any]:
        provider = self._provider()
        try:
            if provider == "openai":
                raw = self._openai(frame)
            elif provider == "gemini":
                raw = self._gemini(frame)
            elif provider == "anthropic":
                raw = self._anthropic(frame)
            else:
                raw = self._mock(frame)
            result = self._parse(raw)
        except Exception as exc:
            result = self._fallback(str(exc))
        result["provider"] = provider
        result["approved"] = self.is_approved(result)
        return result

    def is_approved(self, result: dict[str, Any]) -> bool:
        return (
            bool(result.get("is_real_person"))
            and not bool(result.get("is_deepfake"))
            and not bool(result.get("is_printed_photo"))
            and not bool(result.get("is_screen_replay"))
            and bool(result.get("face_visible"))
            and not bool(result.get("multiple_faces"))
            and float(result.get("confidence", 0.0)) >= self.threshold
        )

    def _provider(self) -> str:
        if self.openai_key and self._can_import("openai"):
            return "openai"
        if self.gemini_key and self._can_import("google.generativeai"):
            return "gemini"
        if self.anthropic_key and self._can_import("anthropic"):
            return "anthropic"
        return "mock"

    def _openai(self, frame: np.ndarray) -> str:
        import openai

        client = openai.OpenAI(api_key=self.openai_key)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": USER_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{self._frame_base64(frame)}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            max_tokens=300,
            temperature=0.1,
        )
        return response.choices[0].message.content

    def _gemini(self, frame: np.ndarray) -> str:
        import google.generativeai as genai

        genai.configure(api_key=self.gemini_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(
            [
                f"{SYSTEM_PROMPT}\n\n{USER_PROMPT}",
                {"mime_type": "image/jpeg", "data": self._frame_bytes(frame)},
            ],
            generation_config={"temperature": 0.1, "max_output_tokens": 300},
        )
        return response.text

    def _anthropic(self, frame: np.ndarray) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.anthropic_key)
        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{SYSTEM_PROMPT}\n\n{USER_PROMPT}"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": self._frame_base64(frame),
                            },
                        },
                    ],
                }
            ],
        )
        return response.content[0].text

    def _mock(self, frame: np.ndarray) -> str:
        cv2 = self._cv2()
        if cv2 is None or frame.size == 0:
            return json.dumps(self._fallback("opencv_unavailable"))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        face_visible = len(faces) > 0
        lighting_ok = 50 < brightness < 210
        confidence = min(1.0, (blur / 500.0) * 0.45 + (0.45 if face_visible else 0.0))
        return json.dumps(
            {
                "is_real_person": bool(face_visible and lighting_ok and blur > 80),
                "is_deepfake": False,
                "is_printed_photo": bool(blur < 50),
                "is_screen_replay": False,
                "face_visible": bool(face_visible),
                "face_centered": bool(face_visible),
                "lighting_ok": bool(lighting_ok),
                "multiple_faces": bool(len(faces) > 1),
                "suspicious_objects": False,
                "confidence": round(confidence, 3),
                "reason": f"mock blur={blur:.0f} brilho={brightness:.0f} faces={len(faces)}",
            }
        )

    def _parse(self, raw: str) -> dict[str, Any]:
        content = raw.strip()
        if "```" in content:
            parts = content.split("```")
            content = parts[1] if len(parts) > 1 else content
            if content.startswith("json"):
                content = content[4:]
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}") + 1
            data = json.loads(content[start:end]) if start >= 0 and end > start else {}
        defaults = {
            "is_real_person": False,
            "is_deepfake": False,
            "is_printed_photo": False,
            "is_screen_replay": False,
            "face_visible": False,
            "face_centered": False,
            "lighting_ok": False,
            "multiple_faces": False,
            "suspicious_objects": False,
            "confidence": 0.0,
            "reason": "sem motivo",
        }
        return {**defaults, **data}

    def _fallback(self, reason: str) -> dict[str, Any]:
        return {
            "is_real_person": False,
            "is_deepfake": False,
            "is_printed_photo": False,
            "is_screen_replay": False,
            "face_visible": False,
            "face_centered": False,
            "lighting_ok": False,
            "multiple_faces": False,
            "suspicious_objects": False,
            "confidence": 0.0,
            "reason": reason[:120],
        }

    def _frame_base64(self, frame: np.ndarray) -> str:
        return base64.b64encode(self._frame_bytes(frame)).decode("utf-8")

    def _frame_bytes(self, frame: np.ndarray) -> bytes:
        cv2 = self._cv2()
        if cv2 is None:
            return b""
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buffer.tobytes() if ok else b""

    def _can_import(self, module: str) -> bool:
        try:
            __import__(module)
        except ImportError:
            return False
        return True

    def _cv2(self) -> Any | None:
        try:
            import cv2
        except ImportError:
            return None
        return cv2
