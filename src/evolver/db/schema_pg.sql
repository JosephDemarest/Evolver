-- Evolver state — Postgres dialect of schema.sql (shared multi-host coordination substrate).
-- Near-verbatim translation: INTEGER PRIMARY KEY -> BIGSERIAL, REAL -> DOUBLE PRECISION (epoch
-- seconds + USD stay plain doubles, NOT timestamptz, so they match the Python-written values
-- byte-for-byte), 0/1 INTEGER flags kept as INTEGER. Tables are ordered so every REFERENCES
-- target already exists (candidates before the tables that point at it). A test asserts this
-- schema and schema.sql expose identical table/column sets.

-- candidates: every program variant. parent_id encodes lineage (a forest); generation 0 = seed.
CREATE TABLE IF NOT EXISTS candidates (
    id              BIGSERIAL PRIMARY KEY,
    task_id         TEXT NOT NULL,
    parent_id       BIGINT REFERENCES candidates(id),
    generation      INTEGER NOT NULL DEFAULT 0,
    git_commit      TEXT,
    code_path       TEXT,                            -- runs/<id>/solution.py (local to one host)
    code            TEXT,                            -- champion source, so other hosts can rehydrate it
    hypothesis      TEXT,
    proposer_backend TEXT,
    builder_backend  TEXT,
    verifier_backend TEXT,
    agent            TEXT,
    persona          TEXT,
    status          TEXT NOT NULL DEFAULT 'built',
    created_at      DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidates_parent ON candidates(parent_id);
CREATE INDEX IF NOT EXISTS idx_candidates_task ON candidates(task_id);

CREATE TABLE IF NOT EXISTS jobs (
    id            BIGSERIAL PRIMARY KEY,
    task_id       TEXT,
    candidate_id  BIGINT REFERENCES candidates(id),
    role          TEXT NOT NULL,
    backend       TEXT,
    status        TEXT NOT NULL DEFAULT 'queued',
    attempts      INTEGER NOT NULL DEFAULT 0,
    payload_json  TEXT,
    result_json   TEXT,
    error         TEXT,
    created_at    DOUBLE PRECISION NOT NULL,
    updated_at    DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, id);

CREATE TABLE IF NOT EXISTS scores (
    id            BIGSERIAL PRIMARY KEY,
    candidate_id  BIGINT NOT NULL REFERENCES candidates(id),
    metric        TEXT NOT NULL,
    value         DOUBLE PRECISION NOT NULL,
    unit          TEXT,
    is_primary    INTEGER NOT NULL DEFAULT 0,
    higher_better INTEGER NOT NULL DEFAULT 0,
    n_iters       INTEGER,
    correctness_ok INTEGER,
    significant   INTEGER,
    validity      TEXT NOT NULL DEFAULT 'pending',
    verified      INTEGER NOT NULL DEFAULT 0,
    detail_json   TEXT,
    created_at    DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scores_candidate ON scores(candidate_id);
CREATE INDEX IF NOT EXISTS idx_scores_primary ON scores(candidate_id, is_primary, verified);

CREATE TABLE IF NOT EXISTS blackboard (
    id            BIGSERIAL PRIMARY KEY,
    candidate_id  BIGINT REFERENCES candidates(id),
    author_role   TEXT,
    author_backend TEXT,
    author_agent  TEXT,
    kind          TEXT NOT NULL DEFAULT 'note',
    body          TEXT NOT NULL,
    created_at    DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_blackboard_recent ON blackboard(created_at DESC);

CREATE TABLE IF NOT EXISTS ledger (
    id            BIGSERIAL PRIMARY KEY,
    job_id        BIGINT,
    backend       TEXT NOT NULL,
    role          TEXT,
    model         TEXT,
    phase         TEXT NOT NULL DEFAULT 'reserved',
    est_cost_usd  DOUBLE PRECISION NOT NULL DEFAULT 0,
    cost_usd      DOUBLE PRECISION NOT NULL DEFAULT 0,
    tokens_in     INTEGER NOT NULL DEFAULT 0,
    tokens_out    INTEGER NOT NULL DEFAULT 0,
    job_count     INTEGER NOT NULL DEFAULT 1,
    created_at    DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_backend ON ledger(backend, created_at);

CREATE TABLE IF NOT EXISTS backend_state (
    backend          TEXT PRIMARY KEY,
    enabled          INTEGER NOT NULL DEFAULT 0,
    cap_usd          DOUBLE PRECISION,
    cap_jobs         INTEGER,
    spent_usd        DOUBLE PRECISION NOT NULL DEFAULT 0,
    used_jobs        INTEGER NOT NULL DEFAULT 0,
    is_locked_active INTEGER NOT NULL DEFAULT 0,
    updated_at       DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS config_kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gen_jobs (
    id            BIGSERIAL PRIMARY KEY,
    task_id       TEXT NOT NULL,
    backend       TEXT,
    agent         TEXT,
    role_backends TEXT,
    persona       TEXT,
    status        TEXT NOT NULL DEFAULT 'queued',
    lease_owner   TEXT,
    lease_expires DOUBLE PRECISION,
    attempts      INTEGER NOT NULL DEFAULT 0,
    max_attempts  INTEGER NOT NULL DEFAULT 2,
    result_json   TEXT,
    error         TEXT,
    created_at    DOUBLE PRECISION NOT NULL,
    updated_at    DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_genjobs_claim ON gen_jobs(task_id, status, id);

CREATE TABLE IF NOT EXISTS rate_buckets (
    backend       TEXT PRIMARY KEY,
    tpm           INTEGER,
    rpm           INTEGER,
    tokens_avail  DOUBLE PRECISION NOT NULL DEFAULT 0,
    reqs_avail    DOUBLE PRECISION NOT NULL DEFAULT 0,
    last_refill   DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at    DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS host_status (
    owner      TEXT PRIMARY KEY,
    host       TEXT,
    cores      INTEGER,
    ram_gb     DOUBLE PRECISION,
    sandbox    TEXT,
    pid        INTEGER,
    started    DOUBLE PRECISION,
    last_seen  DOUBLE PRECISION,
    completed  INTEGER NOT NULL DEFAULT 0
);
