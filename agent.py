"""Локальный агент посещаемости ShiftEye (agent.py).

Возможности:
- Работает с USB-камерой, HTTP/IP-потоком телефона, RTSP-камерой или папкой с тестовыми фото.
- Автоматический реконнект при обрыве Wi-Fi / камеры.
- Обработка 1–2 FPS + опциональная детекция движения (бережно к CPU слабого ПК).
- Анти-дубль (cooldown) по каждому сотруднику.
- Оффлайн-буфер в SQLite и автоматическая доотправка в Supabase при восстановлении интернета.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from config import load_settings
from db import OrganizationInfo, ShiftEyeDB
from face_engine import FaceEngine, FaceEngineError, KnownEmbedding, draw_face_box

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("shifteye.agent")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class MotionDetector:
    """Простая детекция движения по разнице серых кадров (дёшево по CPU)."""

    def __init__(self, threshold: int) -> None:
        self.threshold = threshold
        self._prev_gray: np.ndarray | None = None

    def has_motion(self, frame: np.ndarray) -> bool:
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (15, 15), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            return True

        diff = cv2.absdiff(self._prev_gray, gray)
        _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        changed_pixels = int(cv2.countNonZero(thresh))
        self._prev_gray = gray
        return changed_pixels >= self.threshold


def read_image_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def log_attendance_result(result) -> None:
    status_ru = "ВОВРЕМЯ" if result.status == "on_time" else f"ОПОЗДАНИЕ ({result.minutes_late} мин)"
    sync_tag = " [В ОФФЛАЙН-ОЧЕРЕДИ]" if result.queued else " [Supabase OK]"
    logger.info(
        "ОТМЕТКА: %s | %s | %s | сходство=%.3f%s",
        result.full_name,
        result.occurred_at.strftime("%H:%M:%S"),
        status_ru,
        result.confidence,
        sync_tag,
    )


def process_frame(
    frame: np.ndarray,
    engine: FaceEngine,
    known_faces: list[KnownEmbedding],
    db: ShiftEyeDB,
    org: OrganizationInfo,
    threshold: float,
    cooldown_sec: int,
    last_seen: dict[str, float],
    source_label: str,
    show_preview: bool,
) -> bool:
    """Обрабатывает один кадр. Возвращает False если пользователь нажал Q в окне превью."""
    faces = engine.detect_and_embed(frame)
    now_mono = time.monotonic()

    if not faces and not show_preview:
        return True

    preview = frame.copy() if show_preview else None

    for face in faces:
        match, score = engine.match_embedding(face.embedding, known_faces, threshold)
        if match is None:
            if preview is not None:
                draw_face_box(preview, face.bbox, f"Unknown ({score:.2f})", (0, 120, 255))
            continue

        prev_time = last_seen.get(match.employee_id)
        if prev_time is not None and (now_mono - prev_time) < cooldown_sec:
            remaining = int(cooldown_sec - (now_mono - prev_time))
            if preview is not None:
                draw_face_box(
                    preview,
                    face.bbox,
                    f"{match.full_name} [cooldown {remaining}s]",
                    (200, 200, 0),
                )
            continue

        result = db.record_attendance(
            org=org,
            employee=match,
            confidence=score,
            source_name=source_label,
            event_type="check_in",
        )
        last_seen[match.employee_id] = now_mono
        log_attendance_result(result)

        if preview is not None:
            color = (0, 200, 0) if result.status == "on_time" else (0, 0, 255)
            draw_face_box(preview, face.bbox, f"{match.full_name} ({score:.2f})", color)

    if preview is not None:
        cv2.imshow(f"ShiftEye Agent - {org.name} (Q=exit)", preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return False

    return True


def run_folder_mode(
    folder: Path,
    engine: FaceEngine,
    known_faces: list[KnownEmbedding],
    db: ShiftEyeDB,
    org: OrganizationInfo,
    threshold: float,
    cooldown_sec: int,
    last_seen: dict[str, float],
    source_label: str,
    show_preview: bool,
) -> int:
    """Тестовый прогон по папке с изображениями (без камеры)."""
    if not folder.exists() or not folder.is_dir():
        logger.error("Папка с тестовыми кадрами не найдена: %s", folder)
        return 2

    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        logger.warning("В папке %s нет изображений (%s).", folder, ", ".join(sorted(IMAGE_EXTENSIONS)))
        return 0

    logger.info("Обработка папки: %s (%d файлов)", folder, len(files))
    for path in files:
        frame = read_image_unicode(path)
        if frame is None:
            logger.warning("Пропуск нечитаемого файла: %s", path.name)
            continue
        logger.info("Кадр: %s", path.name)
        keep_going = process_frame(
            frame=frame,
            engine=engine,
            known_faces=known_faces,
            db=db,
            org=org,
            threshold=threshold,
            cooldown_sec=cooldown_sec,
            last_seen=last_seen,
            source_label=f"{source_label}/{path.name}",
            show_preview=show_preview,
        )
        if not keep_going:
            break

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Локальный агент учёта посещаемости ShiftEye")
    parser.add_argument("--source-type", choices=["camera", "http", "rtsp", "folder"], default=None)
    parser.add_argument("--source", default=None, help="Переопределить VIDEO_SOURCE из .env")
    parser.add_argument("--preview", action="store_true", help="Показать окно превью с рамками лиц")
    parser.add_argument("--no-motion", action="store_true", help="Отключить фильтр по движению")
    parser.add_argument("--refresh-sec", type=int, default=300, help="Интервал обновления базы лиц (сек)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        settings = load_settings()
        source_type = args.source_type or settings.video_source_type
        source_raw = args.source if args.source is not None else settings.video_source_raw
        show_preview = args.preview or settings.show_preview
        use_motion = False if args.no_motion else settings.motion_detection

        # Определяем видеоисточник
        if source_type == "camera":
            source: int | str | Path = int(source_raw)
        elif source_type == "folder":
            p = Path(source_raw)
            source = p if p.is_absolute() else (Path(__file__).resolve().parent / p).resolve()
        else:
            source = source_raw

        source_label = settings.source_label if args.source is None else f"{source_type}:{source_raw}"
        if "@" in source_label and "://" in source_label:
            prefix, rest = source_label.split("://", 1)
            _, host_part = rest.rsplit("@", 1)
            source_label = f"{prefix}://***@{host_part}"

        db = ShiftEyeDB(settings)
        # Пробуем доотправить накопившееся с прошлого запуска
        pending_start = db.local.count_pending_events()
        if pending_start:
            logger.info("В оффлайн-очереди найдено событий: %d — пробуем отправить...", pending_start)
            db.flush_offline_queue()

        org = db.get_organization(settings.tenant_id, allow_cache=True)
        known_faces = db.load_known_embeddings(org.tenant_id, allow_cache=True)

        logger.info(
            "Агент ShiftEye запущен | Точка: %s | Начало смены: %s (+%d мин) | Лиц в базе: %d | Источник: %s",
            org.name,
            org.shift_start_time[:5],
            org.grace_minutes,
            len(known_faces),
            source_label,
        )
        if not known_faces:
            logger.warning(
                "База эмбеддингов пуста для tenant_id=%s. Зарегистрируйте сотрудников через enroll.py.",
                org.tenant_id,
            )

        engine = FaceEngine(
            models_dir=settings.models_dir,
            min_face_size=settings.min_face_size,
        )
        last_seen: dict[str, float] = {}

        if source_type == "folder":
            code = run_folder_mode(
                folder=source,  # type: ignore[arg-type]
                engine=engine,
                known_faces=known_faces,
                db=db,
                org=org,
                threshold=settings.match_threshold,
                cooldown_sec=settings.cooldown_sec,
                last_seen=last_seen,
                source_label=source_label,
                show_preview=show_preview,
            )
            db.flush_offline_queue()
            cv2.destroyAllWindows()
            return code

        # Режим видеопотока (USB / телефон HTTP / RTSP) с авто-реконнектом
        frame_interval = 1.0 / settings.process_fps
        motion_detector = MotionDetector(settings.motion_threshold) if use_motion else None
        last_process_ts = 0.0
        last_sync_ts = time.monotonic()
        last_refresh_ts = time.monotonic()
        cap: cv2.VideoCapture | None = None

        try:
            while True:
                if cap is None or not cap.isOpened():
                    logger.info("Подключение к видеопотоку (%s)...", source_label)
                    cap = cv2.VideoCapture(source)  # type: ignore[arg-type]
                    if not cap.isOpened():
                        logger.warning(
                            "Камера/телефон недоступны. Повторное подключение через %d сек...",
                            settings.reconnect_delay_sec,
                        )
                        cap.release()
                        cap = None
                        time.sleep(settings.reconnect_delay_sec)
                        continue
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    logger.info("Видеопоток подключён.")

                ok, frame = cap.read()
                if not ok or frame is None:
                    logger.warning(
                        "Потерян сигнал от камеры/Wi-Fi. Реконнект через %d сек...",
                        settings.reconnect_delay_sec,
                    )
                    cap.release()
                    cap = None
                    time.sleep(settings.reconnect_delay_sec)
                    continue

                now_mono = time.monotonic()

                # Периодическая доотправка оффлайн-очереди
                if (now_mono - last_sync_ts) >= settings.sync_interval_sec:
                    last_sync_ts = now_mono
                    if db.local.count_pending_events() > 0:
                        db.flush_offline_queue()

                # Периодическое обновление списка сотрудников и эмбеддингов
                if (now_mono - last_refresh_ts) >= args.refresh_sec:
                    last_refresh_ts = now_mono
                    try:
                        known_faces = db.load_known_embeddings(org.tenant_id, allow_cache=True)
                        logger.info("База эмбеддингов обновлена: %d записей.", len(known_faces))
                    except Exception as exc:
                        logger.warning("Не удалось обновить базу эмбеддингов: %s", exc)

                # Ограничение частоты обработки кадров (1–2 FPS)
                if (now_mono - last_process_ts) < frame_interval:
                    if show_preview:
                        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                            break
                    continue
                last_process_ts = now_mono

                # Фильтр движения (экономит CPU на слабом ПК)
                if motion_detector is not None and not motion_detector.has_motion(frame):
                    if show_preview:
                        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                            break
                    continue

                keep_going = process_frame(
                    frame=frame,
                    engine=engine,
                    known_faces=known_faces,
                    db=db,
                    org=org,
                    threshold=settings.match_threshold,
                    cooldown_sec=settings.cooldown_sec,
                    last_seen=last_seen,
                    source_label=source_label,
                    show_preview=show_preview,
                )
                if not keep_going:
                    break

        except KeyboardInterrupt:
            logger.info("Остановка агента по Ctrl+C...")
        finally:
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            if db.local.count_pending_events() > 0:
                logger.info("Финальная попытка доотправки оффлайн-очереди...")
                db.flush_offline_queue()

        return 0

    except (ValueError, FaceEngineError) as exc:
        logger.error("Ошибка конфигурации/модели: %s", exc)
        return 2
    except Exception as exc:
        logger.exception("Критическая ошибка агента: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
