"""Preserve the pipeline review queue, clinician-independent source metadata and validation flags."""

from alembic import op

revision = "002"
down_revision = "001"


def upgrade():
    op.get_bind().exec_driver_sql("""
    create table extraction.review_inputs(
      run_id text references extraction.runs,eid text references clinical.encounters,
      reasons text[] not null,llm_fields text[] not null,primary key(run_id,eid));
    create index pending_source on source.source_records(eid) where blocked;
    create index decisions_by_assignment on review.decisions(aid,rid,field_key);
    create index linked_events on review.current_values(field_key) where field_key in ('stroke_episode_id','previous_stroke_episode_id');
    """)


def downgrade():
    raise RuntimeError("Restore a verified backup instead of deleting clinical data.")
