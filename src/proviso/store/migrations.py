"""Programmatic Alembic migration and database health helpers."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import text
from sqlalchemy.engine import Connection

from proviso.config import Settings
from proviso.errors import ConfigError
from proviso.observability import get_logger
from proviso.store.db import dispose_engine, get_engine, require_postgres_dsn, safe_dsn_summary

log = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def find_alembic_ini(ini_path: Path | None = None) -> Path:
    """Locate ``alembic.ini`` from *ini_path*, the current directory, or repo root."""
    if ini_path is not None:
        if ini_path.is_file():
            return ini_path.resolve()
        raise ConfigError(f"Alembic config file not found: {ini_path}")

    for candidate in (Path.cwd() / "alembic.ini", _REPO_ROOT / "alembic.ini"):
        if candidate.is_file():
            return candidate.resolve()

    raise ConfigError(
        "Could not locate alembic.ini in the current working directory or repository root."
    )


def build_alembic_config(dsn: str, *, ini_path: Path | None = None) -> Config:
    """Build an Alembic ``Config`` injecting *dsn* safely via ``attributes``."""
    resolved_ini = find_alembic_ini(ini_path)
    cfg = Config(str(resolved_ini))
    cfg.set_main_option("script_location", str(resolved_ini.parent / "migrations"))
    cfg.attributes["dsn"] = dsn
    cfg.attributes["configure_logger"] = False
    return cfg


def upgrade_database(
    dsn: str,
    revision: str = "head",
    *,
    ini_path: Path | None = None,
) -> None:
    """Apply Alembic migrations forward to *revision* (default ``head``)."""
    cfg = build_alembic_config(dsn, ini_path=ini_path)
    log.info("db.upgrade.start", revision=revision, **safe_dsn_summary(dsn))
    command.upgrade(cfg, revision)
    log.info("db.upgrade.done", revision=revision, **safe_dsn_summary(dsn))


def downgrade_database(
    dsn: str,
    revision: str,
    *,
    ini_path: Path | None = None,
) -> None:
    """Revert Alembic migrations to an explicit *revision*."""
    cfg = build_alembic_config(dsn, ini_path=ini_path)
    log.info("db.downgrade.start", revision=revision, **safe_dsn_summary(dsn))
    command.downgrade(cfg, revision)
    log.info("db.downgrade.done", revision=revision, **safe_dsn_summary(dsn))


def check_database_schema(
    dsn: str,
    *,
    ini_path: Path | None = None,
) -> None:
    """Fail if ORM models drift from the database schema at the head migration."""
    cfg = build_alembic_config(dsn, ini_path=ini_path)
    log.info("db.check.start", **safe_dsn_summary(dsn))
    command.check(cfg)
    log.info("db.check.ok", **safe_dsn_summary(dsn))


def _read_revision(sync_conn: Connection) -> str | None:
    return MigrationContext.configure(sync_conn).get_current_revision()


async def get_current_revision(settings: Settings) -> str | None:
    """Return the database's current Alembic revision (or ``None`` if unmigrated)."""
    dsn = require_postgres_dsn(settings)
    engine = get_engine(settings)
    try:
        async with engine.connect() as conn:
            return await conn.run_sync(_read_revision)
    finally:
        await dispose_engine(dsn)


async def ping_database(settings: Settings) -> str:
    """Connect to PostgreSQL and return the server's ``SELECT version()`` string."""
    dsn = require_postgres_dsn(settings)
    engine = get_engine(settings)
    try:
        async with engine.connect() as conn:
            result = await conn.execute(text("SELECT version()"))
            version = str(result.scalar_one())
            log.info("db.ping.ok", **safe_dsn_summary(dsn))
            return version
    finally:
        await dispose_engine(dsn)
