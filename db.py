"""Работа с Supabase и локальной SQLite-очередью (оффлайн-буфер и кэш)."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from config import Settings
from face_engine import MODEL_NAME, KnownEmbedding

logger = logging.getLogger("shifteye.db")


@dataclass(frozen=True)
class OrganizationInfo:
    tenant_id: str
    name: str
    timezone_name: str
    shift_start_time: str  # HH:MM:SS
    shift_end_time: str    # HH:MM:SS
    grace_minutes: int


@dataclass(frozen=True)
class AttendanceResult:
    client_event_id: str
    employee_id: str
    full_name: str
    status: str         # on_time | late
    minutes_late: int
    occurred_at: datetime
    confidence: float
    queued: bool        # True если ушло в оффлайн-очередь SQLite


def parse_shift_time(raw: str | None, default: time = time(9, 0)) -> time:
    if not raw:
        return default
    parts = raw.strip().split(":")
    try:
        hour = int(parts[0])
        minute = int(parts[1]) if len(parts) > 1 else 0
        second = int(float(parts[2])) if len(parts) > 2 else 0
        return time(hour=hour, minute=minute, second=second)
    except (ValueError, IndexError):
        return default


def compute_lateness(
    occurred_at_local: datetime,
    shift_start_str: str,
    grace_minutes: int,
) -> tuple[str, int]:
    """Возвращает (status, minutes_late): 'on_time' или 'late' и количество минут опоздания."""
    shift_t = parse_shift_time(shift_start_str)
    scheduled_dt = datetime.combine(occurred_at_local.date(), shift_t, tzinfo=occurred_at_local.tzinfo)
    deadline_dt = scheduled_dt + timedelta(minutes=max(0, grace_minutes))

    if occurred_at_local <= deadline_dt:
        return "on_time", 0

    delta_minutes = int((occurred_at_local - scheduled_dt).total_seconds() // 60)
    return "late", max(1, delta_minutes)


class LocalStore:
    """Локальный SQLite-буфер событий и кэш эмбеддингов/настроек точки."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS pending_events (
                    client_event_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    employee_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL,
                    minutes_late INTEGER NOT NULL DEFAULT 0,
                    source_name TEXT,
                    occurred_at TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cached_org (
                    tenant_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cached_embeddings (
                    tenant_id TEXT NOT NULL,
                    employee_id TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    custom_shift_start TEXT,
                    embedding TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def enqueue_event(self, payload: dict[str, Any], error_text: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO pending_events (
                    client_event_id, tenant_id, employee_id, event_type,
                    status, confidence, minutes_late, source_name,
                    occurred_at, attempts, last_error, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    payload["client_event_id"],
                    payload["tenant_id"],
                    payload["employee_id"],
                    payload["event_type"],
                    payload["status"],
                    payload.get("confidence"),
                    payload.get("minutes_late", 0),
                    payload.get("source_name"),
                    payload["occurred_at"],
                    error_text[:500],
                    now_iso,
                ),
            )

    def list_pending_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT client_event_id, tenant_id, employee_id, event_type,
                       status, confidence, minutes_late, source_name, occurred_at
                FROM pending_events
                ORDER BY occurred_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_pending_events(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pending_events").fetchone()
            return int(row["cnt"]) if row else 0

    def mark_event_sent(self, client_event_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM pending_events WHERE client_event_id = ?", (client_event_id,))

    def mark_event_failed(self, client_event_id: str, error_text: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_events
                SET attempts = attempts + 1, last_error = ?
                WHERE client_event_id = ?
                """,
                (error_text[:500], client_event_id),
            )

    def save_org_cache(self, org: OrganizationInfo) -> None:
        payload = json.dumps(
            {
                "tenant_id": org.tenant_id,
                "name": org.name,
                "timezone_name": org.timezone_name,
                "shift_start_time": org.shift_start_time,
                "shift_end_time": org.shift_end_time,
                "grace_minutes": org.grace_minutes,
            },
            ensure_ascii=False,
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cached_org (tenant_id, payload, updated_at)
                VALUES (?, ?, ?)
                """,
                (org.tenant_id, payload, now_iso),
            )

    def load_org_cache(self, tenant_id: str) -> OrganizationInfo | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM cached_org WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        if not row:
            return None
        data = json.loads(row["payload"])
        return OrganizationInfo(**data)

    def save_embeddings_cache(self, tenant_id: str, items: list[KnownEmbedding]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM cached_embeddings WHERE tenant_id = ?", (tenant_id,))
            conn.executemany(
                """
                INSERT INTO cached_embeddings (
                    tenant_id, employee_id, full_name, custom_shift_start, embedding, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        tenant_id,
                        item.employee_id,
                        item.full_name,
                        item.custom_shift_start,
                        json.dumps(item.embedding.tolist()),
                        now_iso,
                    )
                    for item in items
                ],
            )

    def load_embeddings_cache(self, tenant_id: str) -> list[KnownEmbedding]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT employee_id, full_name, custom_shift_start, embedding
                FROM cached_embeddings
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchall()
        result: list[KnownEmbedding] = []
        for r in rows:
            emb = np.asarray(json.loads(r["embedding"]), dtype=np.float32)
            norm = float(np.linalg.norm(emb))
            if norm > 0.0:
                emb = emb / norm
            result.append(
                KnownEmbedding(
                    employee_id=r["employee_id"],
                    full_name=r["full_name"],
                    custom_shift_start=r["custom_shift_start"],
                    embedding=emb,
                )
            )
        return result


class ShiftEyeDB:
    """Единый интерфейс к Supabase + оффлайн-очереди/кэшу SQLite."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.local = LocalStore(settings.local_db_path)
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self.settings.validate_supabase()
            try:
                from supabase import create_client
            except ImportError as exc:
                raise RuntimeError(
                    "Не установлен пакет supabase. Выполните: pip install -r requirements.txt"
                ) from exc
            self._client = create_client(self.settings.supabase_url, self.settings.supabase_key)
        return self._client

    def get_organization(self, tenant_id: str | None = None, allow_cache: bool = True) -> OrganizationInfo:
        tid = tenant_id or self.settings.tenant_id
        try:
            resp = (
                self.client.table("organizations")
                .select("tenant_id, name, timezone, shift_start_time, shift_end_time, grace_minutes")
                .eq("tenant_id", tid)
                .limit(1)
                .execute()
            )
            if not resp.data:
                raise RuntimeError(
                    f"Организация с tenant_id={tid} не найдена в таблице organizations. "
                    "Проверьте supabase_schema.sql и TENANT_ID в .env."
                )
            row = resp.data[0]
            org = OrganizationInfo(
                tenant_id=row["tenant_id"],
                name=row["name"],
                timezone_name=row.get("timezone") or self.settings.timezone_name,
                shift_start_time=row.get("shift_start_time") or "09:00:00",
                shift_end_time=row.get("shift_end_time") or "21:00:00",
                grace_minutes=int(row.get("grace_minutes") or 5),
            )
            self.local.save_org_cache(org)
            return org
        except Exception as exc:
            if allow_cache:
                cached = self.local.load_org_cache(tid)
                if cached is not None:
                    logger.warning(
                        "Нет связи с Supabase (%s). Используется кэш организации: %s",
                        exc,
                        cached.name,
                    )
                    return cached
            raise

    def load_known_embeddings(self, tenant_id: str | None = None, allow_cache: bool = True) -> list[KnownEmbedding]:
        """Загружает эмбеддинги активных сотрудников точки (с кэшированием в SQLite)."""
        tid = tenant_id or self.settings.tenant_id
        try:
            emp_resp = (
                self.client.table("employees")
                .select("id, full_name, custom_shift_start, is_active")
                .eq("tenant_id", tid)
                .eq("is_active", True)
                .execute()
            )
            employees_by_id = {row["id"]: row for row in (emp_resp.data or [])}

            emb_resp = (
                self.client.table("face_embeddings")
                .select("employee_id, embedding, model_name")
                .eq("tenant_id", tid)
                .eq("model_name", MODEL_NAME)
                .execute()
            )

            items: list[KnownEmbedding] = []
            for row in emb_resp.data or []:
                emp = employees_by_id.get(row["employee_id"])
                if not emp:
                    continue
                raw_vec = row["embedding"]
                if isinstance(raw_vec, str):
                    raw_vec = json.loads(raw_vec)
                vec = np.asarray(raw_vec, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec = vec / norm
                items.append(
                    KnownEmbedding(
                        employee_id=emp["id"],
                        full_name=emp["full_name"],
                        custom_shift_start=emp.get("custom_shift_start"),
                        embedding=vec,
                    )
                )

            self.local.save_embeddings_cache(tid, items)
            return items
        except Exception as exc:
            if allow_cache:
                cached = self.local.load_embeddings_cache(tid)
                if cached:
                    logger.warning(
                        "Нет связи с Supabase (%s). Загружено %d эмбеддингов из локального кэша.",
                        exc,
                        len(cached),
                    )
                    return cached
            raise

    def create_or_get_employee(
        self,
        tenant_id: str,
        full_name: str,
        position: str = "Сотрудник",
        custom_shift_start: str | None = None,
    ) -> dict[str, Any]:
        """Ищет сотрудника по ФИО в рамках tenant_id или создаёт нового."""
        existing = (
            self.client.table("employees")
            .select("id, full_name, position, custom_shift_start, is_active")
            .eq("tenant_id", tenant_id)
            .eq("full_name", full_name)
            .limit(1)
            .execute()
        )
        if existing.data:
            emp = existing.data[0]
            if not emp.get("is_active", True):
                self.client.table("employees").update({"is_active": True}).eq("id", emp["id"]).execute()
            return emp

        payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "full_name": full_name,
            "position": position,
            "is_active": True,
        }
        if custom_shift_start:
            payload["custom_shift_start"] = custom_shift_start

        created = self.client.table("employees").insert(payload).execute()
        if not created.data:
            raise RuntimeError("Supabase не вернул созданную запись сотрудника.")
        return created.data[0]

    def save_face_embedding(
        self,
        tenant_id: str,
        employee_id: str,
        embedding: np.ndarray,
        sample_label: str = "primary",
        reference_thumbnail: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "employee_id": employee_id,
            "model_name": MODEL_NAME,
            "embedding": [round(float(x), 6) for x in embedding.reshape(-1)],
            "sample_label": sample_label,
        }
        if reference_thumbnail:
            payload["reference_thumbnail"] = reference_thumbnail

        resp = self.client.table("face_embeddings").insert(payload).execute()
        if not resp.data:
            raise RuntimeError("Не удалось сохранить эмбеддинг лица в Supabase.")
        return resp.data[0]

    def record_attendance(
        self,
        org: OrganizationInfo,
        employee: KnownEmbedding,
        confidence: float,
        source_name: str,
        event_type: str = "check_in",
        occurred_at: datetime | None = None,
    ) -> AttendanceResult:
        tz = ZoneInfo(org.timezone_name) if org.timezone_name else self.settings.timezone
        local_dt = (occurred_at or datetime.now(tz)).astimezone(tz)
        shift_start = employee.custom_shift_start or org.shift_start_time
        status, minutes_late = compute_lateness(local_dt, shift_start, org.grace_minutes)
        client_event_id = str(uuid.uuid4())

        payload = {
            "client_event_id": client_event_id,
            "tenant_id": org.tenant_id,
            "employee_id": employee.employee_id,
            "event_type": event_type,
            "status": status,
            "confidence": round(float(confidence), 4),
            "minutes_late": minutes_late,
            "source_name": source_name,
            "occurred_at": local_dt.astimezone(timezone.utc).isoformat(),
        }

        queued = False
        try:
            self.client.table("attendance_logs").upsert(
                payload, on_conflict="client_event_id"
            ).execute()
        except Exception as exc:
            queued = True
            self.local.enqueue_event(payload, str(exc))
            logger.warning(
                "Сбой отправки в Supabase (%s). Событие %s сохранено в оффлайн-очередь.",
                exc,
                client_event_id,
            )

        return AttendanceResult(
            client_event_id=client_event_id,
            employee_id=employee.employee_id,
            full_name=employee.full_name,
            status=status,
            minutes_late=minutes_late,
            occurred_at=local_dt,
            confidence=confidence,
            queued=queued,
        )

    def flush_offline_queue(self, limit: int = 100) -> tuple[int, int]:
        """Пытается доотправить накопленные события. Возвращает (отправлено, осталось)."""
        pending = self.local.list_pending_events(limit=limit)
        if not pending:
            return 0, 0

        sent = 0
        for row in pending:
            try:
                self.client.table("attendance_logs").upsert(
                    row, on_conflict="client_event_id"
                ).execute()
                self.local.mark_event_sent(row["client_event_id"])
                sent += 1
            except Exception as exc:
                self.local.mark_event_failed(row["client_event_id"], str(exc))
                # Прерываем пачку при потере сети, чтобы не тратить время на таймауты
                logger.warning("Оффлайн-синхронизация приостановлена: %s", exc)
                break

        remaining = self.local.count_pending_events()
        if sent:
            logger.info("Доотправлено из оффлайн-очереди: %d (осталось: %d)", sent, remaining)
        return sent, remaining

    def get_daily_report(self, report_date: date, tenant_id: str | None = None) -> dict[str, Any]:
        """Формирует сводку посещаемости за выбранный календарный день в часовом поясе точки."""
        tid = tenant_id or self.settings.tenant_id
        org = self.get_organization(tid, allow_cache=False)
        tz = ZoneInfo(org.timezone_name) if org.timezone_name else self.settings.timezone

        day_start_local = datetime.combine(report_date, time.min, tzinfo=tz)
        day_end_local = day_start_local + timedelta(days=1)

        emp_resp = (
            self.client.table("employees")
            .select("id, full_name, position, custom_shift_start, is_active")
            .eq("tenant_id", tid)
            .eq("is_active", True)
            .order("full_name")
            .execute()
        )
        employees = emp_resp.data or []

        log_resp = (
            self.client.table("attendance_logs")
            .select("employee_id, event_type, status, minutes_late, confidence, occurred_at, source_name")
            .eq("tenant_id", tid)
            .gte("occurred_at", day_start_local.astimezone(timezone.utc).isoformat())
            .lt("occurred_at", day_end_local.astimezone(timezone.utc).isoformat())
            .order("occurred_at")
            .execute()
        )
        logs = log_resp.data or []

        first_check_in: dict[str, dict[str, Any]] = {}
        for row in logs:
            if row.get("event_type", "check_in") != "check_in":
                continue
            eid = row["employee_id"]
            if eid not in first_check_in:
                first_check_in[eid] = row

        report_rows: list[dict[str, Any]] = []
        summary = {"total": len(employees), "on_time": 0, "late": 0, "absent": 0}

        for emp in employees:
            eid = emp["id"]
            shift_start = emp.get("custom_shift_start") or org.shift_start_time
            check_in = first_check_in.get(eid)

            if check_in:
                dt_local = datetime.fromisoformat(
                    check_in["occurred_at"].replace("Z", "+00:00")
                ).astimezone(tz)
                status = check_in["status"]
                minutes_late = int(check_in.get("minutes_late") or 0)
                if status == "late":
                    summary["late"] += 1
                else:
                    summary["on_time"] += 1
                report_rows.append(
                    {
                        "employee_id": eid,
                        "full_name": emp["full_name"],
                        "position": emp.get("position") or "Сотрудник",
                        "shift_start": shift_start[:5],
                        "check_in_time": dt_local.strftime("%H:%M:%S"),
                        "status": status,
                        "minutes_late": minutes_late,
                        "confidence": check_in.get("confidence"),
                    }
                )
            else:
                summary["absent"] += 1
                report_rows.append(
                    {
                        "employee_id": eid,
                        "full_name": emp["full_name"],
                        "position": emp.get("position") or "Сотрудник",
                        "shift_start": shift_start[:5],
                        "check_in_time": "—",
                        "status": "absent",
                        "minutes_late": 0,
                        "confidence": None,
                    }
                )

        return {
            "date": report_date.isoformat(),
            "organization": org,
            "summary": summary,
            "rows": report_rows,
            "pending_offline_events": self.local.count_pending_events(),
        }
