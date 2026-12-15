from pathlib import Path

from alembic import op

revision = "001"
down_revision = None


def upgrade():
    op.get_bind().exec_driver_sql(Path("migrations/v1.sql").read_text())


def downgrade():
    raise RuntimeError("Restore a verified backup instead of deleting clinical data.")
