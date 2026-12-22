"""Отчёт посещаемости ShiftEye за день (report.py).

Режимы запуска:
  1) Консольная таблица за сегодня:
     python report.py

  2) Экспорт в CSV (UTF-8 BOM для корректного открытия в Excel на Windows):
     python report.py --date 2026-12-22 --csv reports/2026-12-22.csv

  3) Минимальный локальный веб-экран (FastAPI):
     python report.py --serve
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import logging
import sys
from datetime import date, datetime
from pathlib import Path

from config import load_settings
from db import ShiftEyeDB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("shifteye.report")

STATUS_LABELS = {
    "on_time": "Вовремя",
    "late": "Опоздал",
    "absent": "Не отмечен",
}


def parse_report_date(raw: str | None, fallback_tz) -> date:
    if not raw:
        return datetime.now(fallback_tz).date()
    return date.fromisoformat(raw.strip())


def format_csv_string(report: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(
        [
            "Дата",
            "Точка",
            "Сотрудник",
            "Должность",
            "Начало смены",
            "Время прихода",
            "Статус",
            "Минут опоздания",
        ]
    )
    org_name = report["organization"].name
    for row in report["rows"]:
        writer.writerow(
            [
                report["date"],
                org_name,
                row["full_name"],
                row["position"],
                row["shift_start"],
                row["check_in_time"],
                STATUS_LABELS.get(row["status"], row["status"]),
                row["minutes_late"],
            ]
        )
    return buf.getvalue()


def save_csv(report: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig нужен для корректной кириллицы в Microsoft Excel на Windows
    out_path.write_text(format_csv_string(report), encoding="utf-8-sig")
    return out_path


def print_console_report(report: dict) -> None:
    org = report["organization"]
    s = report["summary"]
    print()
    print(f"=== ShiftEye | {org.name} | {report['date']} ===")
    print(
        f"График: {org.shift_start_time[:5]} (допуск +{org.grace_minutes} мин) | "
        f"Всего: {s['total']} | Вовремя: {s['on_time']} | Опоздали: {s['late']} | Не отмечены: {s['absent']}"
    )
    if report["pending_offline_events"]:
        print(f"Внимание: в локальной оффлайн-очереди ожидают отправки событий: {report['pending_offline_events']}")
    print("-" * 88)
    print(f"{'Сотрудник':<28} {'Смена':<7} {'Приход':<10} {'Статус':<14} {'Опоздание':<10}")
    print("-" * 88)
    for row in report["rows"]:
        status_text = STATUS_LABELS.get(row["status"], row["status"])
        late_text = f"{row['minutes_late']} мин" if row["minutes_late"] > 0 else "—"
        print(
            f"{row['full_name'][:27]:<28} "
            f"{row['shift_start']:<7} "
            f"{row['check_in_time']:<10} "
            f"{status_text:<14} "
            f"{late_text:<10}"
        )
    print("-" * 88)
    print()


def render_html(report: dict) -> str:
    org = report["organization"]
    s = report["summary"]
    rows_html = []
    for row in report["rows"]:
        status_cls = f"badge-{row['status']}"
        status_label = STATUS_LABELS.get(row["status"], row["status"])
        late_text = f"{row['minutes_late']} мин" if row["minutes_late"] > 0 else "—"
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(row['full_name'])}</td>"
            f"<td>{html.escape(row['position'])}</td>"
            f"<td>{html.escape(row['shift_start'])}</td>"
            f"<td>{html.escape(row['check_in_time'])}</td>"
            f"<td><span class='badge {status_cls}'>{html.escape(status_label)}</span></td>"
            f"<td>{html.escape(late_text)}</td>"
            "</tr>"
        )

    offline_banner = ""
    if report["pending_offline_events"]:
        offline_banner = (
            f"<div class='warn'>В локальной оффлайн-очереди ожидают отправки событий: "
            f"<b>{report['pending_offline_events']}</b></div>"
        )

    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ShiftEye — Отчёт за {html.escape(report['date'])}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 24px; background: #f6f8fa; color: #1f2937; }}
    .wrap {{ max-width: 960px; margin: 0 auto; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px; }}
    h1 {{ margin: 0; font-size: 22px; }}
    .sub {{ color: #6b7280; font-size: 14px; margin-top: 4px; }}
    form {{ display: flex; gap: 8px; align-items: center; }}
    input[type=date], button, a.btn {{
      padding: 8px 12px; border-radius: 8px; border: 1px solid #d1d5db; font-size: 14px;
      background: #fff; color: #111827; text-decoration: none; cursor: pointer;
    }}
    button.primary {{ background: #2563eb; color: #fff; border-color: #2563eb; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px; }}
    .card .num {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
    .warn {{ background: #fef3c7; border: 1px solid #f59e0b; padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; border: 1px solid #e5e7eb; }}
    th, td {{ padding: 11px 12px; text-align: left; border-bottom: 1px solid #f3f4f6; font-size: 14px; }}
    th {{ background: #f9fafb; font-weight: 600; color: #374151; }}
    .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .badge-on_time {{ background: #dcfce7; color: #166534; }}
    .badge-late {{ background: #fee2e2; color: #991b1b; }}
    .badge-absent {{ background: #e5e7eb; color: #374151; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>ShiftEye — {html.escape(org.name)}</h1>
        <div class="sub">Начало смены: {html.escape(org.shift_start_time[:5])} (допуск +{org.grace_minutes} мин) · Часовой пояс: {html.escape(org.timezone_name)}</div>
      </div>
      <form method="get" action="/">
        <input type="date" name="date" value="{html.escape(report['date'])}">
        <button class="primary" type="submit">Показать</button>
        <a class="btn" href="/api/report.csv?date={html.escape(report['date'])}">Скачать CSV</a>
      </form>
    </header>
    {offline_banner}
    <div class="cards">
      <div class="card"><div class="sub">Всего сотрудников</div><div class="num">{s['total']}</div></div>
      <div class="card"><div class="sub">Вовремя</div><div class="num" style="color:#16a34a">{s['on_time']}</div></div>
      <div class="card"><div class="sub">Опоздали</div><div class="num" style="color:#dc2626">{s['late']}</div></div>
      <div class="card"><div class="sub">Не отмечены</div><div class="num" style="color:#6b7280">{s['absent']}</div></div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Сотрудник</th>
          <th>Должность</th>
          <th>Смена</th>
          <th>Время прихода</th>
          <th>Статус</th>
          <th>Опоздание</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html) if rows_html else '<tr><td colspan="6">Сотрудники не добавлены.</td></tr>'}
      </tbody>
    </table>
  </div>
</body>
</html>"""


def serve_web_report(settings, db: ShiftEyeDB, tenant_id: str) -> None:
    try:
        from fastapi import FastAPI, Query
        from fastapi.responses import HTMLResponse, PlainTextResponse, Response
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "Для веб-отчёта установите fastapi и uvicorn: pip install -r requirements.txt"
        ) from exc

    app = FastAPI(title="ShiftEye Daily Report")

    @app.get("/", response_class=HTMLResponse)
    def index(date_str: str | None = Query(default=None, alias="date")):
        try:
            target_date = parse_report_date(date_str, settings.timezone)
            report = db.get_daily_report(target_date, tenant_id=tenant_id)
            return HTMLResponse(render_html(report))
        except Exception as exc:
            return HTMLResponse(
                f"<h2>Ошибка получения отчёта</h2><pre>{html.escape(str(exc))}</pre>",
                status_code=503,
            )

    @app.get("/api/report.csv")
    def download_csv(date_str: str | None = Query(default=None, alias="date")):
        try:
            target_date = parse_report_date(date_str, settings.timezone)
            report = db.get_daily_report(target_date, tenant_id=tenant_id)
            csv_bytes = ("\ufeff" + format_csv_string(report)).encode("utf-8")
            filename = f"shifteye_{target_date.isoformat()}.csv"
            return Response(
                content=csv_bytes,
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except Exception as exc:
            return PlainTextResponse(f"Ошибка: {exc}", status_code=503)

    logger.info(
        "Локальный веб-отчёт запущен: http://%s:%d",
        settings.report_host,
        settings.report_port,
    )
    uvicorn.run(app, host=settings.report_host, port=settings.report_port, log_level="warning")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Отчёт посещаемости ShiftEye за день")
    parser.add_argument("--date", default=None, help="Дата в формате YYYY-MM-DD (по умолчанию сегодня)")
    parser.add_argument("--tenant-id", default=None, help="Переопределить TENANT_ID из .env")
    parser.add_argument(
        "--csv",
        nargs="?",
        const="auto",
        default=None,
        help="Сохранить отчёт в CSV (можно указать путь к файлу)",
    )
    parser.add_argument("--serve", action="store_true", help="Запустить локальный веб-экран (FastAPI)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        settings = load_settings()
        settings.validate_supabase()
        tenant_id = args.tenant_id or settings.tenant_id
        db = ShiftEyeDB(settings)

        if args.serve:
            serve_web_report(settings, db, tenant_id)
            return 0

        target_date = parse_report_date(args.date, settings.timezone)
        report = db.get_daily_report(target_date, tenant_id=tenant_id)
        print_console_report(report)

        if args.csv is not None:
            out_path = (
                Path("reports") / f"shifteye_{target_date.isoformat()}.csv"
                if args.csv == "auto"
                else Path(args.csv)
            )
            saved = save_csv(report, out_path)
            logger.info("CSV-отчёт сохранён: %s", saved.resolve())

        return 0
    except ValueError as exc:
        logger.error("Ошибка конфигурации/даты: %s", exc)
        return 2
    except Exception as exc:
        logger.error("Не удалось сформировать отчёт (проверьте сеть и Supabase): %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
