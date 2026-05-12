import math
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class ChallengeType(StrEnum):
    turn_right = "turn_right"
    turn_left = "turn_left"
    blink = "blink"
    look_up = "look_up"


CHALLENGE_MESSAGES = {
    ChallengeType.turn_right: "Vire a cabeça para a direita",
    ChallengeType.turn_left: "Vire a cabeça para a esquerda",
    ChallengeType.blink: "Pisque os olhos duas vezes",
    ChallengeType.look_up: "Olhe para cima",
}

CHALLENGE_ORDER = [
    ChallengeType.turn_right,
    ChallengeType.turn_left,
    ChallengeType.blink,
    ChallengeType.look_up,
]


@dataclass
class ActiveChallengeState:
    challenges_done: list[ChallengeType] = field(default_factory=list)
    current_index: int = 0
    challenge_started_at: float = field(default_factory=time.time)
    blink_counter: int = 0
    blink_closed_frames: int = 0
    active_ok: bool = False
    failed: bool = False
    message: str = CHALLENGE_MESSAGES[ChallengeType.turn_right]
    telemetry: dict[str, float] = field(default_factory=dict)

    @property
    def current_challenge(self) -> ChallengeType | None:
        if self.current_index >= len(CHALLENGE_ORDER):
            return None
        return CHALLENGE_ORDER[self.current_index]

    def advance(self) -> None:
        challenge = self.current_challenge
        if challenge is not None:
            self.challenges_done.append(challenge)
        self.current_index += 1
        self.challenge_started_at = time.time()
        self.blink_counter = 0
        self.blink_closed_frames = 0
        if self.current_index >= len(CHALLENGE_ORDER):
            self.active_ok = True
            self.message = "Desafios ativos confirmados"
        else:
            self.message = CHALLENGE_MESSAGES[CHALLENGE_ORDER[self.current_index]]

    def progress(self) -> float:
        return len(self.challenges_done) / len(CHALLENGE_ORDER)


class ActiveChallengeService:
    yaw_threshold = 18.0
    pitch_threshold = -12.0
    ear_threshold = 0.22
    blink_frames = 2
    challenge_timeout = 12.0
    left_eye = [33, 160, 158, 133, 153, 144]
    right_eye = [362, 385, 387, 263, 373, 380]

    def __init__(self) -> None:
        self._mesh: Any | None = None
        self._mesh_checked = False
        self._haar: Any | None = None
        self._haar_eye: Any | None = None

    def evaluate(self, frame: np.ndarray, state: ActiveChallengeState) -> ActiveChallengeState:
        if state.active_ok or state.failed:
            return state
        if time.time() - state.challenge_started_at > self.challenge_timeout:
            state.failed = True
            state.message = "Tempo esgotado no desafio ativo"
            return state
        mesh = self._mediapipe_mesh()
        if mesh is not None:
            return self._evaluate_mediapipe(frame, state, mesh)
        return self._evaluate_haar(frame, state)

    def _evaluate_mediapipe(
        self,
        frame: np.ndarray,
        state: ActiveChallengeState,
        mesh: Any,
    ) -> ActiveChallengeState:
        cv2 = self._cv2()
        if cv2 is None:
            return state
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = mesh.process(rgb)
        if not result.multi_face_landmarks:
            state.message = "Posicione o rosto no centro"
            return state
        landmarks = result.multi_face_landmarks[0].landmark
        yaw, pitch, roll = self._head_pose(cv2, landmarks, width, height)
        left_ear = self._ear(self._eye_points(landmarks, width, height, self.left_eye))
        right_ear = self._ear(self._eye_points(landmarks, width, height, self.right_eye))
        ear = (left_ear + right_ear) / 2.0
        state.telemetry = {
            "yaw": round(yaw, 3),
            "pitch": round(pitch, 3),
            "roll": round(roll, 3),
            "ear": round(ear, 4),
        }
        return self._check_current(state, yaw, pitch, ear)

    def _evaluate_haar(self, frame: np.ndarray, state: ActiveChallengeState) -> ActiveChallengeState:
        cv2 = self._cv2()
        if cv2 is None:
            return state
        self._ensure_haar(cv2)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) == 0:
            state.message = "Rosto não detectado"
            return state
        x, y, width, height = faces[0]
        center_x = x + width // 2
        frame_width = frame.shape[1]
        challenge = state.current_challenge
        if challenge == ChallengeType.turn_right and center_x > frame_width * 0.60:
            state.advance()
        elif challenge == ChallengeType.turn_left and center_x < frame_width * 0.40:
            state.advance()
        elif challenge == ChallengeType.blink:
            roi = gray[y : y + height, x : x + width]
            eyes = self._haar_eye.detectMultiScale(roi, 1.1, 3)
            if len(eyes) == 0:
                state.blink_closed_frames += 1
            else:
                if state.blink_closed_frames >= 3:
                    state.blink_counter += 1
                state.blink_closed_frames = 0
            if state.blink_counter >= 2:
                state.advance()
        elif challenge == ChallengeType.look_up and y < frame.shape[0] * 0.30:
            state.advance()
        if not state.active_ok and state.current_challenge is not None:
            state.message = CHALLENGE_MESSAGES[state.current_challenge]
        return state

    def _check_current(
        self,
        state: ActiveChallengeState,
        yaw: float,
        pitch: float,
        ear: float,
    ) -> ActiveChallengeState:
        challenge = state.current_challenge
        if challenge is None:
            state.active_ok = True
            return state
        state.message = CHALLENGE_MESSAGES[challenge]
        if challenge == ChallengeType.turn_right and yaw > self.yaw_threshold:
            state.advance()
        elif challenge == ChallengeType.turn_left and yaw < -self.yaw_threshold:
            state.advance()
        elif challenge == ChallengeType.blink:
            if ear < self.ear_threshold:
                state.blink_closed_frames += 1
            else:
                if state.blink_closed_frames >= self.blink_frames:
                    state.blink_counter += 1
                state.blink_closed_frames = 0
            if state.blink_counter >= 2:
                state.advance()
        elif challenge == ChallengeType.look_up and pitch > self.pitch_threshold:
            state.advance()
        return state

    def _head_pose(
        self,
        cv2: Any,
        landmarks: Any,
        width: int,
        height: int,
    ) -> tuple[float, float, float]:
        model_points = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, -330.0, -65.0],
                [-225.0, 170.0, -135.0],
                [225.0, 170.0, -135.0],
                [-150.0, -150.0, -125.0],
                [150.0, -150.0, -125.0],
            ],
            dtype=np.float64,
        )
        indexes = [1, 152, 33, 263, 61, 291]
        image_points = np.array(
            [[landmarks[index].x * width, landmarks[index].y * height] for index in indexes],
            dtype=np.float64,
        )
        camera_matrix = np.array(
            [[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]],
            dtype=np.float64,
        )
        ok, rotation_vector, _ = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return 0.0, 0.0, 0.0
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        sy = math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
        yaw = math.degrees(math.atan2(-rotation_matrix[2, 0], sy))
        pitch = math.degrees(math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2]))
        roll = math.degrees(math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))
        return yaw, pitch, roll

    def _eye_points(
        self,
        landmarks: Any,
        width: int,
        height: int,
        indexes: list[int],
    ) -> list[tuple[float, float]]:
        return [(landmarks[index].x * width, landmarks[index].y * height) for index in indexes]

    def _ear(self, points: list[tuple[float, float]]) -> float:
        p1, p2, p3, p4, p5, p6 = points
        vertical_a = math.dist(p2, p6)
        vertical_b = math.dist(p3, p5)
        horizontal = math.dist(p1, p4)
        return (vertical_a + vertical_b) / (2.0 * horizontal + 1e-6)

    def _mediapipe_mesh(self) -> Any | None:
        if self._mesh_checked:
            return self._mesh
        self._mesh_checked = True
        try:
            import mediapipe as mp
        except ImportError:
            return None
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return self._mesh

    def _ensure_haar(self, cv2: Any) -> None:
        if self._haar is not None and self._haar_eye is not None:
            return
        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._haar_eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    def _cv2(self) -> Any | None:
        try:
            import cv2
        except ImportError:
            return None
        return cv2
