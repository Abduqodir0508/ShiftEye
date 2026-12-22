"""Регистрация сотрудника в ShiftEye (enroll.py).

Примеры запуска:
  1) Захват лица с камеры / IP-потока телефона (из .env):
     python enroll.py --name "Иван Иванов" --position "Фармацевт"

  2) Регистрация по файлу фотографии:
     python enroll.py --name "Анна Петрова" --image ./photo.jpg

  3) Свой график и сохранение 1 маленького эталонного фото:
     python enroll.py --name "Олег Сидоров" --image ./oleg.jpg --shift-start 10:00 --save-photo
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
from db import ShiftEyeDB
from face_engine import FaceEngine, FaceEngineError, draw_face_box, make_thumbnail_data_uri

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("shifteye.enroll")


def read_image_unicode(path: Path) -> np.ndarray:
    """Читает изображение с поддержкой кириллицы в путях на Windows."""
    if not path.exists():
        raise FileNotFoundError(f"Файл изображения не найден: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Не удалось декодировать изображение (возможно, файл повреждён): {path}")
    return frame


def capture_face_from_stream(
    source: int | str,
    engine: FaceEngine,
    employee_name: str,
) -> tuple[np.ndarray, object]:
    """Открывает камеру/телефон, показывает превью и захватывает кадр по нажатию ПРОБЕЛ."""
    logger.info("Подключение к источнику видео: %s", source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Камера/телефон недоступны ({source}). "
            "Проверьте индекс камеры, Wi-Fi и URL потока в .env."
        )

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    window_title = f"ShiftEye Enroll - {employee_name} (SPACE=capture, Q=cancel)"
    logger.info("Окно захвата открыто. Посмотрите в камеру и нажмите ПРОБЕЛ для снимка (или Q для отмены).")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                logger.warning("Пустой кадр от камеры, повтор через 0.3 сек...")
                time.sleep(0.3)
                continue

            faces = engine.detect_and_embed(frame)
            preview = frame.copy()
            for face in faces:
                draw_face_box(preview, face.bbox, f"face {face.det_score:.2f}", (0, 200, 0))

            status_text = (
                "Лицо найдено: нажмите ПРОБЕЛ"
                if faces
                else "Лицо не найдено — подойдите ближе"
            )
            cv2.putText(
                preview,
                status_text,
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 0) if faces else (0, 80, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_title, preview)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                raise RuntimeError("Регистрация отменена пользователем.")

            if key == ord(" "):
                if not faces:
                    logger.warning("Лицо не найдено на кадре. Попробуйте ещё раз.")
                    continue
                if len(faces) > 1:
                    logger.warning(
                        "На кадре найдено %d лиц — будет выбрано самое крупное.",
                        len(faces),
                    )
                best = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
                return frame, best
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Регистрация сотрудника ShiftEye в Supabase")
    parser.add_argument("--name", required=True, help="ФИО сотрудника")
    parser.add_argument("--position", default="Сотрудник", help="Должность (по умолчанию: Сотрудник)")
    parser.add_argument("--shift-start", default=None, help="Индивидуальное начало смены, например 09:30")
    parser.add_argument("--image", default=None, help="Путь к фото вместо захвата с камеры")
    parser.add_argument("--source", default=None, help="Переопределить камеру (индекс 0 или HTTP/RTSP URL)")
    parser.add_argument("--tenant-id", default=None, help="Переопределить TENANT_ID из .env")
    parser.add_argument("--label", default="primary", help="Метка эталона (например, primary, glasses)")
    parser.add_argument(
        "--save-photo",
        action="store_true",
        help="Сохранить 1 уменьшенное эталонное фото (base64 JPEG) в face_embeddings",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        settings = load_settings()
        settings.validate_supabase()
        tenant_id = args.tenant_id or settings.tenant_id
        save_photo = args.save_photo or settings.store_reference_photo

        db = ShiftEyeDB(settings)
        org = db.get_organization(tenant_id, allow_cache=False)
        logger.info("Точка: %s (tenant_id=%s)", org.name, org.tenant_id)

        engine = FaceEngine(
            models_dir=settings.models_dir,
            min_face_size=settings.min_face_size,
        )

        if args.image:
            image_path = Path(args.image).expanduser().resolve()
            frame = read_image_unicode(image_path)
            faces = engine.detect_and_embed(frame)
            if not faces:
                logger.error("Лицо не найдено на файле %s. Используйте чёткое фото анфас.", image_path)
                return 2
            if len(faces) > 1:
                logger.warning(
                    "На фото найдено %d лиц — будет использовано самое крупное.",
                    len(faces),
                )
            selected_face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
        else:
            if args.source is not None:
                source: int | str = int(args.source) if args.source.isdigit() else args.source
            else:
                resolved = settings.resolve_video_source()
                if isinstance(resolved, Path):
                    logger.error(
                        "В .env указан VIDEO_SOURCE_TYPE=folder. "
                        "Для регистрации передайте --image <файл> или --source 0 / URL камеры."
                    )
                    return 2
                source = resolved
            frame, selected_face = capture_face_from_stream(source, engine, args.name)

        thumbnail = None
        if save_photo:
            thumbnail = make_thumbnail_data_uri(frame, selected_face.bbox)

        shift_start = args.shift_start
        if shift_start and len(shift_start) == 5:
            shift_start = f"{shift_start}:00"

        employee = db.create_or_get_employee(
            tenant_id=org.tenant_id,
            full_name=args.name.strip(),
            position=args.position.strip(),
            custom_shift_start=shift_start,
        )
        db.save_face_embedding(
            tenant_id=org.tenant_id,
            employee_id=employee["id"],
            embedding=selected_face.embedding,
            sample_label=args.label,
            reference_thumbnail=thumbnail,
        )

        # Обновляем локальный кэш эмбеддингов, чтобы agent.py мог работать сразу
        try:
            cached_items = db.load_known_embeddings(org.tenant_id, allow_cache=False)
            logger.info("Локальный кэш обновлён (%d эмбеддингов).", len(cached_items))
        except Exception:
            pass

        logger.info(
            "Готово! Сотрудник '%s' (id=%s) зарегистрирован с эмбеддингом %d-D.",
            employee["full_name"],
            employee["id"],
            int(selected_face.embedding.size),
        )
        return 0

    except (ValueError, FileNotFoundError, FaceEngineError) as exc:
        logger.error("Ошибка: %s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("Ошибка: %s", exc)
        return 1
    except Exception as exc:
        logger.exception("Неожиданная ошибка (возможно, нет сети до Supabase): %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
