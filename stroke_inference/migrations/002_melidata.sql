ALTER TABLE assessments ADD COLUMN tenant_id text NOT NULL DEFAULT 'development';
ALTER TABLE assessments ADD COLUMN patient_ref text;
ALTER TABLE assessments ADD COLUMN context_json jsonb;
ALTER TABLE assessments ADD COLUMN requested_by text;
ALTER TABLE assessments ADD COLUMN idempotency_key text;
ALTER TABLE assessments DROP CONSTRAINT assessments_source_check;
ALTER TABLE assessments ADD CONSTRAINT assessments_source_check CHECK (source IN ('manual','upload','legacy_api','melidata'));
CREATE INDEX assessments_tenant_patient_idx ON assessments(tenant_id,patient_id,created_at DESC);
CREATE UNIQUE INDEX assessments_tenant_request_idx ON assessments(tenant_id,idempotency_key) WHERE idempotency_key IS NOT NULL;
ALTER TABLE jobs ADD COLUMN tenant_id text NOT NULL DEFAULT 'development';
CREATE TABLE publications (
    id uuid PRIMARY KEY, tenant_id text NOT NULL,
    assessment_id uuid NOT NULL REFERENCES assessments(id), patient_ref text NOT NULL,
    requested_by text NOT NULL, payload_json jsonb NOT NULL,
    status text NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','published','failed')),
    result_json jsonb, error_code text, created_at timestamptz NOT NULL DEFAULT now(), published_at timestamptz,
    UNIQUE(tenant_id,assessment_id)
);
