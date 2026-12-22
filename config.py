"""Конфигурация ShiftEye: загрузка .env и валидация параметров."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on", "да"}


def _parse_int(name: str, default: int, min_value: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Параметр {name} должен быть целым числом, получено: {raw!r}") from exc
    if min_value is not None and val < min_value:
        raise ValueError(f"Параметр {name} должен быть >= {min_value}, получено: {val}")
    return val


def _parse_float(name: str, default: float, min_value: float | None = None) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip().replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"Параметр {name} должен быть числом, получено: {raw!r}") from exc
    if min_value is not None and val < min_value:
        raise ValueError(f"Параметр {name} должен быть >= {min_value}, получено: {val}")
    return val


def _resolve_path(raw: str | None, default: str) -> Path:
    path = Path((raw or default).strip())
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    return path


@dataclass(frozen=True)
class Settings:
    # Supabase
    supabase_url: str
    supabase_key: str

    # Мульти-тенантность
    tenant_id: str
    timezone_name: str

    # Видеопоток
    video_source_type: str  # camera | http | rtsp | folder
    video_source_raw: str

    # Производительность (для слабого ПК)
    process_fps: float
    motion_detection: bool
    motion_threshold: int
    reconnect_delay_sec: int

    # Распознавание лиц
    match_threshold: float
    cooldown_sec: int
    show_preview: bool
    min_face_size: int

    # Локальные данные и оффлайн-очередь
    local_db_path: Path
    models_dir: Path
    sync_interval_sec: int
    store_reference_photo: bool

    # Локальный веб-отчёт
    report_host: str
    report_port: int

    @property
    def timezone(self) -> ZoneInfo:
        try:
            return ZoneInfo(self.timezone_name)
        except ZoneInfoNotFoundError:
            return ZoneInfo("UTC")

    @property
    def source_label(self) -> str:
        """Короткое безопасное имя источника без паролей RTSP."""
        src = self.video_source_raw
        if "@" in src and "://" in src:
            scheme, rest = src.split("://", 1)
            _, host_part = rest.rsplit("@", 1)
            return f"{self.video_source_type}:{scheme}://***@{host_part}"
        return f"{self.video_source_type}:{src}"

    def resolve_video_source(self) -> int | str | Path:
        """Преобразует строковый источник из .env в формат для OpenCV / агента."""
        stype = self.video_source_type
        raw = self.video_source_raw.strip()

        if stype == "camera":
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"Для VIDEO_SOURCE_TYPE=camera укажите индекс камеры (например, 0), получено: {raw!r}"
                ) from exc

        if stype in {"http", "rtsp"}:
            if not raw:
                raise ValueError(f"Для VIDEO_SOURCE_TYPE={stype} нужно указать URL в VIDEO_SOURCE.")
            return raw

        if stype == "folder":
            folder = _resolve_path(raw, "./test_frames")
            return folder

        raise ValueError(
            f"Неизвестный VIDEO_SOURCE_TYPE={stype!r}. Допустимые значения: camera, http, rtsp, folder."
        )

    def validate_supabase(self) -> None:
        """Проверяет, что ключи Supabase заполнены, а не оставлены из .env.example."""
        if not self.supabase_url or "your-project-ref" in self.supabase_url:
            raise ValueError(
                "Не задан SUPABASE_URL в файле .env. Скопируйте .env.example в .env и укажите адрес проекта Supabase."
            )
        if not self.supabase_key or "your-supabase" in self.supabase_key:
            raise ValueError(
                "Не задан SUPABASE_KEY в файле .env. Укажите service_role или anon key проекта Supabase."
            )
        if not self.tenant_id:
            raise ValueError("Не задан TENANT_ID в файле .env.")


def load_settings() -> Settings:
    source_type = os.getenv("VIDEO_SOURCE_TYPE", "camera").strip().lower()
    if source_type not in {"camera", "http", "rtsp", "folder"}:
        raise ValueError(
            f"Неизвестный VIDEO_SOURCE_TYPE={source_type!r}. Используйте: camera, http, rtsp или folder."
        )

    return Settings(
        supabase_url=os.getenv("SUPABASE_URL", "").strip().rstrip("/"),
        supabase_key=os.getenv("SUPABASE_KEY", "").strip(),
        tenant_id=os.getenv("TENANT_ID", "00000000-0000-0000-0000-000000000001").strip(),
        timezone_name=os.getenv("TIMEZONE", "Europe/Moscow").strip(),
        video_source_type=source_type,
        video_source_raw=os.getenv("VIDEO_SOURCE", "0").strip(),
        process_fps=_parse_float("PROCESS_FPS", 1.5, min_value=0.1),
        motion_detection=_parse_bool(os.getenv("MOTION_DETECTION"), default=True),
        motion_threshold=_parse_int("MOTION_THRESHOLD", 2500, min_value=100),
        reconnect_delay_sec=_parse_int("RECONNECT_DELAY_SEC", 5, min_value=1),
        match_threshold=_parse_float("MATCH_THRESHOLD", 0.40, min_value=0.1),
        cooldown_sec=_parse_int("COOLDOWN_SEC", 300, min_value=5),
        show_preview=_parse_bool(os.getenv("SHOW_PREVIEW"), default=False),
        min_face_size=_parse_int("MIN_FACE_SIZE", 60, min_value=20),
        local_db_path=_resolve_path(os.getenv("LOCAL_DB_PATH"), "./data/shifteye_local.sqlite"),
        models_dir=_resolve_path(os.getenv("MODELS_DIR"), "./models"),
        sync_interval_sec=_parse_int("SYNC_INTERVAL_SEC", 30, min_value=5),
        store_reference_photo=_parse_bool(os.getenv("STORE_REFERENCE_PHOTO"), default=False),
        report_host=os.getenv("REPORT_HOST", "127.0.0.1").strip(),
        report_port=_parse_int("REPORT_PORT", 8080, min_value=1),
    )
