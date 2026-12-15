"""Allow explicit withdrawal of manually entered visits and keep independent readers isolated."""

from alembic import op

revision = "004"
down_revision = "003"


def upgrade():
    op.get_bind().exec_driver_sql("""
      alter table review.assignments add column reader_version integer not null default 1;
      create table review.withdrawals(
        eid text primary key references clinical.encounters,
        aid text not null references review.assignments,
        reason text not null,created_at timestamptz not null default now());
      create view clinical.active_visits as
        select e.* from clinical.encounters e where not exists(select from review.withdrawals w where w.eid=e.id);
    """)


def downgrade():
    raise RuntimeError("Restore a verified backup instead of deleting clinical data.")
