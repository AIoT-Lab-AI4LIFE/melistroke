from contextvars import ContextVar

# ContextVar is copied into FastAPI's thread pool, never shared across requests.
current_tenant: ContextVar[str | None] = ContextVar("stroke_tenant", default=None)
