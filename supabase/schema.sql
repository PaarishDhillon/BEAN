-- Run this SQL once in your Supabase project's SQL Editor before deploying to Vercel.
-- Bean uses SUPABASE_SERVICE_ROLE_KEY server-side via PostgREST to persist online runs.
-- Visitors' AI provider API keys stay in browser localStorage and are NEVER stored in this table.

create table if not exists public.bean_online_sessions (
  session_id text primary key,
  goal text not null,
  status text not null default 'running',
  step_count integer not null default 0,
  handoff_count integer not null default 0,
  state jsonb not null default '{}'::jsonb,
  step_ctx jsonb not null default '{}'::jsonb,
  handoff_markdown text not null default '',
  files jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_bean_online_sessions_updated_at
  on public.bean_online_sessions (updated_at desc);

alter table public.bean_online_sessions enable row level security;

grant usage on schema public to service_role;
grant select, insert, update, delete on table public.bean_online_sessions to service_role;
