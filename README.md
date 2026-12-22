# ShiftEye — MVP учёта посещаемости по Face ID

Минимальная мульти-тенантная система учёта прихода сотрудников для аптек, магазинов и локальных точек:
- **Локальная обработка видео** на обычном/слабом ПК (`1–2 FPS` + детекция движения) — видеопоток **не отправляется** в облако.
- **Компактное хранение в Supabase (Free, 500 МБ):** только векторы-эмбеддинги лиц (`128` чисел `float32`, ~1 КБ на сотрудника) и текстовые события прихода.
- **Работа без Visual C++ Build Tools на Windows:** используется OpenCV DNN (`YuNet` + `SFace`).
- **Оффлайн-устойчивость:** при обрыве интернета события буферизуются в локальный SQLite (`data/shifteye_local.sqlite`) и автоматически доотправляются при восстановлении сети.

## Структура проекта

```text
ShiftEye/
├── config.py             # Загрузка и валидация .env
├── face_engine.py        # Детекция и эмбеддинги лиц (OpenCV YuNet + SFace)
├── db.py                 # Supabase клиент + оффлайн-очередь и кэш в SQLite
├── enroll.py             # Регистрация сотрудника (с камеры или по фото)
├── agent.py              # Локальный агент посещаемости (авто-реконнект, cooldown)
├── report.py             # Отчёт за день (консоль, CSV для Excel, FastAPI веб-экран)
├── supabase_schema.sql   # SQL-схема для Supabase (4 таблицы + тестовая точка)
├── requirements.txt      # Зависимости Python
├── .env.example          # Шаблон конфигурации
└── .gitignore
```

## Пошаговый запуск на Windows (PowerShell)

### 1. Виртуальное окружение и зависимости

Требуется Python 3.10–3.12 (при установке отметьте **Add python.exe to PATH**).

```powershell
cd ShiftEye
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Если PowerShell блокирует запуск `Activate.ps1`, выполните один раз для текущего пользователя:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### 2. Настройка базы данных в Supabase

1. Создайте бесплатный проект в [Supabase](https://supabase.com/).
2. Откройте **SQL Editor** и выполните содержимое файла [supabase_schema.sql](./supabase_schema.sql).
   Создадутся таблицы:
   - `organizations` — точки/аптеки (`tenant_id`, график смены, допуск опоздания);
   - `employees` — сотрудники конкретной точки;
   - `face_embeddings` — компактные векторы лиц (без видео);
   - `attendance_logs` — события прихода (`on_time` / `late` / `absent`).
3. Перейдите в **Project Settings → API** и скопируйте:
   - `Project URL` → `SUPABASE_URL`
   - `service_role` key (рекомендуется для локального агента, не публикуйте его в браузер) → `SUPABASE_KEY`

### 3. Файл `.env`

```powershell
Copy-Item .env.example .env
```

Откройте `.env` и заполните `SUPABASE_URL`, `SUPABASE_KEY`, `TENANT_ID` (по умолчанию из SQL-скрипта: `00000000-0000-0000-0000-000000000001`).

### 4. Подключение источника видео

В `.env` меняется только пара параметров `VIDEO_SOURCE_TYPE` и `VIDEO_SOURCE`:

| Сценарий | `VIDEO_SOURCE_TYPE` | Пример `VIDEO_SOURCE` |
|---|---|---|
| Телефон по Wi-Fi (Android **IP Webcam** / **DroidCam**) | `http` | `http://192.168.1.45:8080/video` |
| Веб-камера / USB-камера | `camera` | `0` |
| Камера наблюдения на точке (будущий прод) | `rtsp` | `rtsp://user:pass@192.168.1.100:554/stream1` |
| Тестовая папка с фотографиями | `folder` | `./test_frames` |

> При первом запуске `enroll.py` или `agent.py` автоматически скачаются две компактные ONNX-модели OpenCV (`YuNet` ~230 КБ и `SFace` ~37 МБ) в папку `models/`.

### 5. Регистрация сотрудников (`enroll.py`)

С камеры или телефона (нажмите `ПРОБЕЛ` для захвата, `Q` для отмены):

```powershell
python enroll.py --name "Иван Иванов" --position "Фармацевт"
```

По готовому фото (поддерживаются пути с кириллицей):

```powershell
python enroll.py --name "Анна Петрова" --image "C:\path\to\anna.jpg" --shift-start 09:30
```

При необходимости сохранить 1 уменьшенное эталонное фото (base64 JPEG ~6–15 КБ) добавьте флаг `--save-photo`.

### 6. Запуск агента посещаемости (`agent.py`)

Обычный режим (без окна, для кассы/склада):

```powershell
python agent.py
```

С окном превью (удобно для домашнего теста с телефоном):

```powershell
python agent.py --preview
```

Тест по папке с изображениями (без камеры):

```powershell
python agent.py --source-type folder --source ./test_frames
```

### 7. Отчёт за день (`report.py`)

Консольная таблица за сегодня:

```powershell
python report.py
```

Экспорт в CSV (UTF-8 BOM, корректно открывается в Excel):

```powershell
python report.py --date 2026-12-22 --csv
```

Локальный веб-экран (FastAPI):

```powershell
python report.py --serve
```

После запуска откройте в браузере: `http://127.0.0.1:8080`.

## Оценка расхода лимита Supabase (500 МБ)

- `face_embeddings`: ~1 КБ на 1 эмбеддинг (10 сотрудников × 100 точек ≈ **1 МБ**).
- `attendance_logs`: ~0.25 КБ на 1 событие (100 точек × 10 сотрудников × 30 дней ≈ **7.5 МБ/месяц**).
- Без видео и тяжёлых фото бесплатного тарифа хватит на годы работы десятков точек.
