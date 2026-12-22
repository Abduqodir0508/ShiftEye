"""Локальное распознавание лиц на OpenCV Zoo (YuNet + SFace).

Почему именно YuNet + SFace:
- Работают из коробки в opencv-python>=4.8 на Windows БЕЗ dlib, CMake и C++ Build Tools.
- Низкая нагрузка на CPU (подходят для слабого ПК на кассе/складе).
- Компактный вектор-эмбеддинг: 128 чисел float32 (~0.5–1 КБ в Supabase JSONB).
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import httpx
import numpy as np

logger = logging.getLogger("shifteye.face")

MODEL_NAME = "sface_2021dec"

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


class FaceEngineError(RuntimeError):
    """Ошибка инициализации или работы движка распознавания лиц."""


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]  # x, y, w, h
    det_score: float
    embedding: np.ndarray  # shape (128,), float32, L2-normalized


@dataclass(frozen=True)
class KnownEmbedding:
    employee_id: str
    full_name: str
    embedding: np.ndarray  # shape (128,), float32, L2-normalized
    custom_shift_start: str | None = None


def _normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _download_model(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".onnx.part")
    logger.info("Скачивание модели %s ...", target.name)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=1024 * 64):
                    if chunk:
                        fh.write(chunk)
        tmp_path.replace(target)
        logger.info("Модель сохранена: %s (%.1f МБ)", target, target.stat().st_size / (1024 * 1024))
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise FaceEngineError(
            f"Не удалось скачать модель {target.name} из {url}. "
            f"Проверьте интернет или скачайте файл вручную в папку {target.parent}."
        ) from exc


def ensure_models(models_dir: Path) -> tuple[Path, Path]:
    yunet_path = models_dir / YUNET_FILENAME
    sface_path = models_dir / SFACE_FILENAME

    if not yunet_path.exists():
        _download_model(YUNET_URL, yunet_path)
    if not sface_path.exists():
        _download_model(SFACE_URL, sface_path)

    return yunet_path, sface_path


class FaceEngine:
    """Обёртка над cv2.FaceDetectorYN (YuNet) и cv2.FaceRecognizerSF (SFace)."""

    def __init__(
        self,
        models_dir: Path,
        det_score_threshold: float = 0.75,
        min_face_size: int = 60,
    ) -> None:
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise FaceEngineError(
                "Ваша версия opencv-python не поддерживает FaceDetectorYN/FaceRecognizerSF. "
                "Установите opencv-python>=4.8.1."
            )

        yunet_path, sface_path = ensure_models(models_dir)
        self.min_face_size = min_face_size
        self._input_size = (320, 320)

        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                self._input_size,
                det_score_threshold,
                0.3,
                5000,
            )
            self._recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        except cv2.error as exc:
            raise FaceEngineError(
                f"Ошибка загрузки ONNX-моделей из {models_dir}: {exc}"
            ) from exc

    def detect_and_embed(self, frame: np.ndarray) -> list[DetectedFace]:
        """Находит все подходящие лица на кадре и возвращает их L2-нормированные эмбеддинги."""
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        if (width, height) != self._input_size:
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)

        _, raw_faces = self._detector.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[DetectedFace] = []
        for face in raw_faces:
            x, y, w, h = (int(face[0]), int(face[1]), int(face[2]), int(face[3]))
            score = float(face[14])

            if w < self.min_face_size or h < self.min_face_size:
                continue

            aligned = self._recognizer.alignCrop(frame, face)
            feature = self._recognizer.feature(aligned)
            emb = _normalize(feature)
            results.append(DetectedFace(bbox=(x, y, w, h), det_score=score, embedding=emb))

        return results

    @staticmethod
    def match_embedding(
        embedding: np.ndarray,
        known_faces: Iterable[KnownEmbedding],
        threshold: float,
    ) -> tuple[KnownEmbedding | None, float]:
        """Сравнивает эмбеддинг с базой по косинусному сходству."""
        query = _normalize(embedding)
        best_match: KnownEmbedding | None = None
        best_score = -1.0

        for known in known_faces:
            score = float(np.dot(query, known.embedding))
            if score > best_score:
                best_score = score
                best_match = known

        if best_match is not None and best_score >= threshold:
            return best_match, best_score
        return None, max(best_score, 0.0)


def make_thumbnail_data_uri(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    size: int = 180,
    quality: int = 70,
) -> str:
    """Создаёт 1 компактное эталонное JPEG-фото в формате base64 data URI (обычно 6–15 КБ)."""
    h_img, w_img = frame.shape[:2]
    x, y, w, h = bbox
    pad_x = int(w * 0.25)
    pad_y = int(h * 0.25)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame

    thumb = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise FaceEngineError("Не удалось закодировать уменьшенное эталонное фото в JPEG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def draw_face_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int] = (0, 200, 0),
) -> None:
    """Рисует рамку и подпись на кадре (для режима --preview)."""
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    y_text = max(24, y - 8)
    cv2.putText(
        frame,
        label,
        (x, y_text),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )
