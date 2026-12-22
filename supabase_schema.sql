-- =============================================================================
-- ShiftEye — SQL-схема для Supabase (PostgreSQL)
-- Оптимизирована под бесплатный тариф (лимит 500 МБ):
--   * Храним только компактные векторы-эмбеддинги лиц (128 float = ~0.5–1 КБ)
--   * Не храним видео и потоки кадров
--   * Максимум 1 опциональное маленькое эталонное фото (например, 200x200 JPEG)
--     в виде URL или компактного text/bytea только если действительно нужно
-- =============================================================================

-- Расширение для генерации UUID (обычно уже включено в Supabase)
create extension if not exists pgcrypto;

-- -----------------------------------------------------------------------------
-- 1. Организации / точки (мульти-тенантность)
-- -----------------------------------------------------------------------------
create table if not exists public.organizations (
    id uuid primary key default gen_random_uuid(),
    tenant_id uuid not null unique default gen_random_uuid(),
    name text not null,
    address text,
    timezone text not null default 'Europe/Moscow',
    -- График смены по умолчанию для точки
    shift_start_time time not null default '09:00:00',
    shift_end_time time not null default '21:00:00',
    grace_minutes integer not null default 5 check (grace_minutes >= 0 and grace_minutes <= 120),
    is_active boolean not null default true,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

comment on table public.organizations is 'Точки/организации (аптеки, магазины). Каждая изолирована по tenant_id.';

-- -----------------------------------------------------------------------------
-- 2. Сотрудники точки
-- -----------------------------------------------------------------------------
create table if not exists public.employees (
    id uuid primary key default gen_random_uuid(),
    tenant_id uuid not null references public.organizations(tenant_id) on delete cascade,
    full_name text not null,
    position text default 'Сотрудник',
    -- Необязательный индивидуальный график (если null — берётся из organizations)
    custom_shift_start time,
    -- Необязательный URL или путь к 1 эталонному фото (лучше в Supabase Storage или оставить null)
    reference_photo_url text,
    is_active boolean not null default true,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_employees_tenant_active
    on public.employees (tenant_id, is_active);

-- -----------------------------------------------------------------------------
-- 3. Компактные эмбеддинги лиц (вектор SFace: 128 чисел float32)
--    1 строка ≈ 1 КБ; 10 сотрудников × 100 точек = ~1 МБ!
-- -----------------------------------------------------------------------------
create table if not exists public.face_embeddings (
    id uuid primary key default gen_random_uuid(),
    tenant_id uuid not null references public.organizations(tenant_id) on delete cascade,
    employee_id uuid not null references public.employees(id) on delete cascade,
    model_name text not null default 'sface_2021dec',
    -- JSON-массив float32 (128 элементов) — работает без pgvector на любом тарифе
    embedding jsonb not null,
    -- Дополнительный эталон при необходимости (не более 1–3 на сотрудника)
    sample_label text default 'primary',
    -- Опциональное уменьшенное фото (<= 30 КБ base64 data URI), по умолчанию null
    reference_thumbnail text,
    created_at timestamptz not null default now()
);

create index if not exists idx_face_embeddings_tenant
    on public.face_embeddings (tenant_id);

create index if not exists idx_face_embeddings_employee
    on public.face_embeddings (employee_id);

-- -----------------------------------------------------------------------------
-- 4. Лог посещаемости (только события, без кадров и видео)
--    1 строка ≈ 0.25 КБ; 10 000 событий ≈ 2.5 МБ!
-- -----------------------------------------------------------------------------
create table if not exists public.attendance_logs (
    id uuid primary key default gen_random_uuid(),
    -- Уникальный ID события с клиента для идемпотентной доотправки из оффлайн-очереди
    client_event_id uuid not null unique,
    tenant_id uuid not null references public.organizations(tenant_id) on delete cascade,
    employee_id uuid not null references public.employees(id) on delete cascade,
    event_type text not null default 'check_in'
        check (event_type in ('check_in', 'check_out')),
    status text not null
        check (status in ('on_time', 'late', 'absent')),
    confidence real,
    minutes_late integer not null default 0 check (minutes_late >= 0),
    source_name text,
    occurred_at timestamptz not null,
    synced_at timestamptz not null default now()
);

create index if not exists idx_attendance_tenant_date
    on public.attendance_logs (tenant_id, occurred_at desc);

create index if not exists idx_attendance_employee_date
    on public.attendance_logs (employee_id, occurred_at desc);

-- -----------------------------------------------------------------------------
-- Триггер обновления updated_at
-- -----------------------------------------------------------------------------
create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists trg_organizations_updated_at on public.organizations;
create trigger trg_organizations_updated_at
    before update on public.organizations
    for each row execute function public.set_updated_at();

drop trigger if exists trg_employees_updated_at on public.employees;
create trigger trg_employees_updated_at
    before update on public.employees
    for each row execute function public.set_updated_at();

-- -----------------------------------------------------------------------------
-- Row Level Security (RLS)
-- ВНИМАНИЕ:
--   Локальный агент с service_role key обходит RLS автоматически.
--   Если позже добавите веб-кабинет с anon key + Supabase Auth,
--   добавьте политики по tenant_id из JWT app_metadata.
-- -----------------------------------------------------------------------------
alter table public.organizations enable row level security;
alter table public.employees enable row level security;
alter table public.face_embeddings enable row level security;
alter table public.attendance_logs enable row level security;

-- Явные права для роли service_role (нужно в новых проектах Supabase)
grant usage on schema public to service_role;
grant select, insert, update, delete on all tables in schema public to service_role;
grant usage, select on all sequences in schema public to service_role;

-- -----------------------------------------------------------------------------
-- Пример стартовой записи (одна тестовая аптека)
-- Скопируйте tenant_id в ваш файл .env
-- -----------------------------------------------------------------------------
insert into public.organizations (
    tenant_id,
    name,
    address,
    timezone,
    shift_start_time,
    shift_end_time,
    grace_minutes
)
values (
    '00000000-0000-0000-0000-000000000001',
    'Аптека Тестовая №1',
    'ул. Примерная, 10',
    'Europe/Moscow',
    '09:00:00',
    '21:00:00',
    5
)
on conflict (tenant_id) do nothing;
