-- Evolver state. One SQLite file is the entire coordination substrate:
-- jobs (queue) · candidates (lineage forest) · scores · blackboard · ledger
-- · backend_state (the human's cost dials) · config_kv (kill-switch & globals).
-- Timestamps are epoch seconds written from Python (portable across sqlite builds).

CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY,
    task_id       TEXT,
    candidate_id  INTEGER REFERENCES candidates(id),
    role          TEXT NOT NULL,
    backend       TEXT,
    status        TEXT NOT NULL DEFAULT 'queued',   -- queued|running|done|failed|refused
    attempts      INTEGER NOT NULL DEFAULT 0,
    payload_json  TEXT,
    result_json   TEXT,
    error         TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, id);

-- candidates: every program variant. parent_id encodes lineage (a forest);
-- generation 0 rows are the seed program.
CREATE TABLE IF NOT EXISTS candidates (
    id              INTEGER PRIMARY KEY,
    task_id         TEXT NOT NULL,
    parent_id       INTEGER REFERENCES candidates(id),
    generation      INTEGER NOT NULL DEFAULT 0,
    git_commit      TEXT,
    code_path       TEXT,                            -- runs/<id>/solution.py (local to one host)
    code            TEXT,                            -- champion source, so other hosts can rehydrate it
    hypothesis      TEXT,
    proposer_backend TEXT,
    builder_backend  TEXT,
    verifier_backend TEXT,                           -- backend that adjudicated this candidate
    agent            TEXT,                           -- agent identity that produced it
    persona          TEXT,                           -- persona/strategy the proposer used
    status          TEXT NOT NULL DEFAULT 'built',   -- built|benched|accepted|rejected|broken
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidates_parent ON candidates(parent_id);
-- best_candidate / candidate_count / leaderboard / agent_stats / playbook all filter by task_id.
CREATE INDEX IF NOT EXISTS idx_candidates_task ON candidates(task_id);

-- scores: measured metrics per candidate; verified=1 only after the verifier passes.
-- valid mirrors the Gemma Challenge's valid/invalid/pending partition.
CREATE TABLE IF NOT EXISTS scores (
    id            INTEGER PRIMARY KEY,
    candidate_id  INTEGER NOT NULL REFERENCES candidates(id),
    metric        TEXT NOT NULL,                     -- 'latency_ms' (primary), 'speedup', ...
    value         REAL NOT NULL,
    unit          TEXT,
    is_primary    INTEGER NOT NULL DEFAULT 0,
    higher_better INTEGER NOT NULL DEFAULT 0,
    n_iters       INTEGER,
    correctness_ok INTEGER,
    significant   INTEGER,
    validity      TEXT NOT NULL DEFAULT 'pending',   -- valid|invalid|pending
    verified      INTEGER NOT NULL DEFAULT 0,        -- 1 = passed second-tier (private) re-verify
    detail_json   TEXT,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scores_candidate ON scores(candidate_id);
-- best_candidate joins scores filtering is_primary + verified for the accepted champion.
CREATE INDEX IF NOT EXISTS idx_scores_primary ON scores(candidate_id, is_primary, verified);

-- blackboard: the public message board. Bounded reads + short bodies keep it from
-- overloading a proposer's context.
CREATE TABLE IF NOT EXISTS blackboard (
    id            INTEGER PRIMARY KEY,
    candidate_id  INTEGER REFERENCES candidates(id),
    author_role   TEXT,
    author_backend TEXT,
    author_agent  TEXT,                              -- agent identity that posted (NULL = legacy)
    kind          TEXT NOT NULL DEFAULT 'note',      -- proposal|result|insight|ruling|warning
    body          TEXT NOT NULL,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_blackboard_recent ON blackboard(created_at DESC);

-- ledger: append-only spend record. Two-phase: a 'reserved' row is written BEFORE a
-- call (and only if it fits the cap); updated to 'committed' with actuals after.
CREATE TABLE IF NOT EXISTS ledger (
    id            INTEGER PRIMARY KEY,
    job_id        INTEGER,
    backend       TEXT NOT NULL,
    role          TEXT,
    model         TEXT,                              -- model slug actually called (NULL: stub/job-metered)
    phase         TEXT NOT NULL DEFAULT 'reserved',  -- reserved|committed|refunded
    est_cost_usd  REAL NOT NULL DEFAULT 0,
    cost_usd      REAL NOT NULL DEFAULT 0,
    tokens_in     INTEGER NOT NULL DEFAULT 0,
    tokens_out    INTEGER NOT NULL DEFAULT 0,
    job_count     INTEGER NOT NULL DEFAULT 1,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_backend ON ledger(backend, created_at);

-- backend_state: the human control surface — enable flag + caps + active-backend lock.
-- Premium backends seed enabled=0 so they can never silently spend.
CREATE TABLE IF NOT EXISTS backend_state (
    backend          TEXT PRIMARY KEY,
    enabled          INTEGER NOT NULL DEFAULT 0,
    cap_usd          REAL,        -- per-backend USD ceiling (NULL = unlimited)
    cap_jobs         INTEGER,     -- per-backend job-count ceiling (NULL = unlimited)
    spent_usd        REAL NOT NULL DEFAULT 0,
    used_jobs        INTEGER NOT NULL DEFAULT 0,
    is_locked_active INTEGER NOT NULL DEFAULT 0,
    updated_at       REAL NOT NULL
);

-- config_kv: global knobs — kill_switch, global_cap_usd, compute_cap, active_backend_lock.
CREATE TABLE IF NOT EXISTS config_kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- gen_jobs: the leased work queue for the worker pool. One row = "run one
-- generation for task_id". Workers atomically LEASE a job (status queued ->
-- leased, with an expiry so a crashed worker's job is reclaimable), run a full
-- generation, then mark it done/failed. Same contract for in-process thread
-- workers and standalone `python -m evolver.worker` processes (even on other hosts).
CREATE TABLE IF NOT EXISTS gen_jobs (
    id            INTEGER PRIMARY KEY,
    task_id       TEXT NOT NULL,
    backend       TEXT,                             -- forced backend (NULL = policy routing)
    agent         TEXT,                             -- agent identity that should run this job
    role_backends TEXT,                             -- JSON {role: backend} for per-role mixing
    persona       TEXT,                             -- persona id bound to the agent
    status        TEXT NOT NULL DEFAULT 'queued',   -- queued|leased|done|failed
    lease_owner   TEXT,
    lease_expires REAL,
    attempts      INTEGER NOT NULL DEFAULT 0,
    max_attempts  INTEGER NOT NULL DEFAULT 2,
    result_json   TEXT,
    error         TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_genjobs_claim ON gen_jobs(task_id, status, id);

-- rate_buckets: a token-bucket per backend for client-side rate limiting (TPM/RPM).
-- Shared in the DB so it paces correctly across BOTH thread workers and standalone
-- worker processes. `*_avail` refill continuously toward the caps; a call must
-- acquire 1 request-permit + its estimated token-permits before dispatch.
CREATE TABLE IF NOT EXISTS rate_buckets (
    backend       TEXT PRIMARY KEY,
    tpm           INTEGER,                          -- tokens/min cap (NULL = unlimited)
    rpm           INTEGER,                          -- requests/min cap (NULL = unlimited)
    tokens_avail  REAL NOT NULL DEFAULT 0,
    reqs_avail    REAL NOT NULL DEFAULT 0,
    last_refill   REAL NOT NULL DEFAULT 0,
    updated_at    REAL NOT NULL DEFAULT 0
);

-- host_status: per-worker liveness + host facts for the cross-host fleet view (`evolver fleet`).
-- Every worker (a thread in `evolver run/up`, or a standalone `evolver worker` process, on any host)
-- upserts its row on start and heartbeats it each generation; the view groups by host. Purely
-- observational — telemetry writes are best-effort and never block real work.
CREATE TABLE IF NOT EXISTS host_status (
    owner      TEXT PRIMARY KEY,                    -- worker lease-owner id (host-pid / agent name)
    host       TEXT,                                -- hostname
    cores      INTEGER,                             -- detected CPU cores on the host
    ram_gb     REAL,                                -- detected total RAM (GB)
    sandbox    TEXT,                                -- sandbox isolation mode in effect
    pid        INTEGER,
    started    REAL,
    last_seen  REAL,
    completed  INTEGER NOT NULL DEFAULT 0           -- generations this worker has finished
);
