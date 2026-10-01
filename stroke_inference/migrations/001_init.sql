CREATE TABLE IF NOT EXISTS schema_migrations (
    version text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS model_versions (
    id uuid PRIMARY KEY,
    checkpoint_sha256 text NOT NULL,
    checkpoint_name text NOT NULL,
    config_sha256 text NOT NULL,
    vocab_sha256 text NOT NULL,
    lab_stats_sha256 text NOT NULL,
    metadata jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (checkpoint_sha256, config_sha256, vocab_sha256, lab_stats_sha256)
);

CREATE TABLE IF NOT EXISTS assessments (
    id uuid PRIMARY KEY,
    patient_id text NOT NULL,
    index_time_iso text NOT NULL,
    model_version_id uuid NOT NULL REFERENCES model_versions(id),
    source text NOT NULL CHECK (source IN ('manual', 'upload', 'legacy_api')),
    source_filename text,
    source_sha256 text,
    source_job_id uuid,
    source_record_index integer,
    input_json jsonb NOT NULL,
    result_json jsonb NOT NULL,
    explanation_json jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS assessments_patient_created_idx ON assessments (patient_id, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS assessments_import_record_idx
    ON assessments (source_job_id, source_record_index)
    WHERE source_job_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS assessment_horizons (
    assessment_id uuid NOT NULL REFERENCES assessments(id) ON DELETE CASCADE,
    label text NOT NULL,
    horizon_days integer NOT NULL,
    probability double precision NOT NULL CHECK (probability >= 0 AND probability <= 1),
    PRIMARY KEY (assessment_id, label)
);

CREATE TABLE IF NOT EXISTS lab_reference_ranges (
    id bigserial PRIMARY KEY,
    lab_name text NOT NULL,
    unit text NOT NULL,
    sex text CHECK (sex IS NULL OR sex IN ('M', 'F', 'UNKNOWN')),
    age_min double precision,
    age_max double precision,
    low double precision,
    high double precision,
    source text NOT NULL,
    effective_from date,
    effective_to date,
    active boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (low IS NOT NULL OR high IS NOT NULL),
    CHECK (low IS NULL OR high IS NULL OR low <= high)
);
CREATE INDEX IF NOT EXISTS lab_reference_lookup_idx ON lab_reference_ranges (lab_name, unit, active);

CREATE TABLE IF NOT EXISTS jobs (
    id uuid PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('import', 'explanation')),
    status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    payload_json jsonb NOT NULL,
    result_json jsonb,
    error text,
    attempts integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    started_at timestamptz,
    finished_at timestamptz
);
CREATE INDEX IF NOT EXISTS jobs_queue_idx ON jobs (status, created_at);
