-- Enable UUID generation
create extension if not exists pgcrypto;

create table if not exists public.issue_clusters (
  id uuid primary key default gen_random_uuid(),
  issue_type text not null,
  summary text,
  severity text not null check (severity in ('low', 'medium', 'high', 'critical')),
  priority text not null default 'medium' check (priority in ('low', 'medium', 'high', 'critical')),
  department text not null,
  latitude double precision not null,
  longitude double precision not null,
  status text not null default 'Open' check (status in ('Open', 'In Progress', 'Resolved')),
  report_count integer not null default 1,
  latest_image_url text,
  visual_signature text,
  embedding jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.reports (
  id uuid primary key default gen_random_uuid(),
  cluster_id uuid not null references public.issue_clusters(id) on delete cascade,
  image_url text,
  description text,
  latitude double precision not null,
  longitude double precision not null,
  issue_type text not null,
  severity text not null check (severity in ('low', 'medium', 'high', 'critical')),
  department text not null,
  status text not null default 'Open' check (status in ('Open', 'In Progress', 'Resolved')),
  visual_signature text,
  embedding jsonb,
  created_at timestamptz not null default now()
);

alter table public.issue_clusters add column if not exists visual_signature text;
alter table public.issue_clusters add column if not exists embedding jsonb;
alter table public.reports add column if not exists visual_signature text;
alter table public.reports add column if not exists embedding jsonb;

create index if not exists idx_issue_clusters_status on public.issue_clusters(status);
create index if not exists idx_issue_clusters_department on public.issue_clusters(department);
create index if not exists idx_issue_clusters_severity on public.issue_clusters(severity);
create index if not exists idx_reports_cluster_id on public.reports(cluster_id);

create or replace function public.update_updated_at_column()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists set_issue_clusters_updated_at on public.issue_clusters;
create trigger set_issue_clusters_updated_at
before update on public.issue_clusters
for each row
execute procedure public.update_updated_at_column();
