"""Command-line interface for Proviso."""

import atexit

import typer

from proviso import __version__
from proviso.config import (
    LimitsConfig,
    get_settings,
    load_limits_config,
    load_models_config,
    validate_profile_credentials,
)
from proviso.errors import ConfigError
from proviso.observability import (
    bind_context,
    clear_context,
    configure_logging,
    get_logger,
    new_request_id,
    shutdown_tracing,
)

app = typer.Typer(
    name="proviso",
    help="Proviso: AI claims advisor for Indian retail health insurance.",
    no_args_is_help=True,
)
config_app = typer.Typer(
    name="config",
    help="Inspect and validate Proviso configuration.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")

log = get_logger(__name__)
_shutdown_registered: bool = False


def _register_tracing_shutdown() -> None:
    global _shutdown_registered
    if not _shutdown_registered:
        atexit.register(shutdown_tracing)
        _shutdown_registered = True


@app.callback()
def main() -> None:
    """Proviso CLI."""
    try:
        settings = get_settings()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None

    configure_logging(settings)
    clear_context()
    bind_context(request_id=new_request_id())
    _register_tracing_shutdown()


@app.command()
def version() -> None:
    """Print the installed Proviso version."""
    log.info("cli.version", version=__version__)
    typer.echo(f"proviso {__version__}")


@config_app.command("show")
def config_show() -> None:
    """Print effective settings as JSON with all secrets masked."""
    settings = get_settings()
    typer.echo(settings.model_dump_json(indent=2))


@config_app.command("check")
def config_check() -> None:
    """Validate environment settings, profile credentials, and YAML config files."""
    try:
        settings = get_settings()
        models = load_models_config(settings.llm.config_dir)
        profile = models.profile(settings.llm.profile)
        validate_profile_credentials(settings, models)
        limits = load_limits_config(settings.llm.config_dir)
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None

    cost_cap = limits.max_cost_usd_per_claim.for_profile(settings.llm.profile)
    typer.echo(
        f"Config OK (env={settings.app.env}, llm_mode={settings.llm.mode}, "
        f"profile={settings.llm.profile}, config_dir={settings.llm.config_dir})"
    )
    typer.echo(f"Roles ({settings.llm.profile}):")
    for role_name, role_cfg in profile.role_items():
        if role_cfg.fallbacks:
            fallbacks = ", ".join(str(ref) for ref in role_cfg.fallbacks)
            typer.echo(f"  - {role_name}: {role_cfg.primary} (fallbacks: {fallbacks})")
        else:
            typer.echo(f"  - {role_name}: {role_cfg.primary} (fallbacks: none)")
    typer.echo(f"Reranker: {profile.reranker}")
    typer.echo(
        f"Embeddings: {models.embeddings.provider}:{models.embeddings.model} "
        f"(dim={models.embeddings.output_dimensionality})"
    )
    typer.echo(f"Cost cap ({settings.llm.profile}): ${cost_cap:.2f}/claim")
    typer.echo(f"Limits loaded: {len(LimitsConfig.model_fields)}")
