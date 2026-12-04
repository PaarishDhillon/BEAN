-- Run this SQL in your Supabase project's SQL Editor (safe to re-run on existing projects).
-- Bean uses SUPABASE_SERVICE_ROLE_KEY server-side via PostgREST to persist online runs and user token quotas.
-- Visitors' custom BYOK keys (if used via Advanced mode) stay in browser localStorage and are NEVER saved here.

create table if not exists public.bean_online_sessions (
  session_id text primary key,
  goal text not null,
  status text not null default 'running',
  step_count integer not null default 0,
  handoff_count integer not null default 0,
  user_id text not null default '',
  user_email text not null default '',
  run_mode text not null default 'byok',
  state jsonb not null default '{}'::jsonb,
  step_ctx jsonb not null default '{}'::jsonb,
  handoff_markdown text not null default '',
  files jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

alter table public.bean_online_sessions
  add column if not exists user_id text not null default '',
  add column if not exists user_email text not null default '',
  add column if not exists run_mode text not null default 'byok';

create index if not exists idx_bean_online_sessions_updated_at
  on public.bean_online_sessions (updated_at desc);

create index if not exists idx_bean_online_sessions_user_updated
  on public.bean_online_sessions (user_id, updated_at desc);

create table if not exists public.bean_user_usage (
  user_id text primary key,
  email text not null default '',
  total_tokens_used bigint not null default 0,
  daily_tokens_used bigint not null default 0,
  daily_limit bigint not null default 100000,
  daily_window text not null default to_char((now() at time zone 'UTC'), 'YYYY-MM-DD'),
  usage_by_model jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now()
);

alter table public.bean_online_sessions enable row level security;
alter table public.bean_user_usage enable row level security;

grant usage on schema public to service_role;
grant select, insert, update, delete on table public.bean_online_sessions to service_role;
grant select, insert, update, delete on table public.bean_user_usage to service_role;
