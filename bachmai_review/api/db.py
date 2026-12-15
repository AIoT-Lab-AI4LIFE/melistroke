import hashlib
import json
import os
import uuid

from sqlalchemy import URL, create_engine, text

engine = create_engine(
    URL.create(
        "postgresql+psycopg",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASS"],
        host="db",
        database=os.getenv("DB_NAME", "registry"),
    ),
    pool_pre_ping=True,
    hide_parameters=True,
)


def run(c, sql, **args):
    return c.execute(text(sql), args)


def one(c, sql, **args):
    return run(c, sql, **args).mappings().first()


def many(c, sql, **args):
    return [dict(x) for x in run(c, sql, **args).mappings()]


def val(c, sql, **args):
    return run(c, sql, **args).scalar()


def uid(*parts):
    return (
        str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(parts)))
        if parts
        else str(uuid.uuid4())
    )


def digest(x):
    return hashlib.sha256(
        x
        if isinstance(x, bytes)
        else json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def js(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, default=str)
