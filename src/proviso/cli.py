"""Command-line interface for Proviso."""

import asyncio
import atexit
import time
from dataclasses import dataclass
from typing import Annotated

import typer
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from proviso import __version__
from proviso.config import (
    LimitsConfig,
    Settings,
    get_settings,
    load_limits_config,
    load_models_config,
    validate_profile_credentials,
)
from proviso.errors import BudgetExceededError, ConfigError, LLMError
from proviso.llm import (
    CostMeter,
    PriceBook,
    configure_llm_cache,
    disable_llm_cache,
    get_chat_model,
)
from proviso.observability import (
    bind_context,
    clear_context,
    configure_logging,
    get_langchain_callbacks,
    get_langfuse,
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
llm_app = typer.Typer(
    name="llm",
    help="Test LLM connectivity, cost metering, and tracing.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")
app.add_typer(llm_app, name="llm")

log = get_logger(__name__)
_shutdown_registered: bool = False
_PING_PROMPT = "Reply with exactly: pong"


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


@dataclass(frozen=True)
class _PingResult:
    role: str
    model_label: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    reply: str
    trace_id: str | None


async def _ping_single_role(
    role_name: str,
    *,
    model_label: str,
    provider: str,
    settings: Settings,
    limits: LimitsConfig,
    price_book: PriceBook,
) -> _PingResult:
    model = get_chat_model(role_name, settings=settings)
    meter = CostMeter.for_run(settings, limits, price_book)
    lf_callbacks = get_langchain_callbacks(settings)
    lf_client = get_langfuse(settings)
    run_config: RunnableConfig = {"callbacks": [meter.callback, *lf_callbacks]}
    messages = [HumanMessage(content=_PING_PROMPT)]

    start = time.perf_counter()
    trace_id: str | None = None
    try:
        if lf_client is not None:
            with lf_client.start_as_current_observation(
                as_type="span",
                name=f"proviso.llm.ping.{role_name}",
            ):
                response = await model.ainvoke(messages, config=run_config)
                trace_id = lf_client.get_current_trace_id()
        else:
            response = await model.ainvoke(messages, config=run_config)
    except (ConfigError, BudgetExceededError, LLMError):
        raise
    except Exception as exc:
        raise LLMError(
            f"LLM ping failed for role {role_name!r} ({model_label}): {type(exc).__name__}: {exc}",
            service=provider,
            details={"role": role_name, "model": model_label},
        ) from exc

    elapsed_ms = max(1, round((time.perf_counter() - start) * 1000))
    if trace_id is None and lf_callbacks:
        candidate = getattr(lf_callbacks[0], "last_trace_id", None)
        if isinstance(candidate, str) and candidate:
            trace_id = candidate

    raw_content = response.content
    reply_text = raw_content.strip() if isinstance(raw_content, str) else str(raw_content).strip()
    return _PingResult(
        role=role_name,
        model_label=model_label,
        latency_ms=elapsed_ms,
        input_tokens=meter.input_tokens,
        output_tokens=meter.output_tokens,
        cost_usd=meter.spent_usd,
        reply=reply_text,
        trace_id=trace_id,
    )


async def _run_llm_ping(role: str, settings: Settings) -> list[_PingResult]:
    models_config = load_models_config(settings.llm.config_dir)
    limits = load_limits_config(settings.llm.config_dir)
    profile = models_config.profile(settings.llm.profile)
    role_map = dict(profile.role_items())

    if role == "all":
        roles_to_ping = list(role_map.keys())
    elif role in role_map:
        roles_to_ping = [role]
    else:
        available = ", ".join(role_map)
        msg = (
            f"Unknown LLM role {role!r} for profile {settings.llm.profile!r}. "
            f"Use 'all' or one of: {available}."
        )
        raise ConfigError(msg)

    cache_enabled = configure_llm_cache(settings) is not None
    try:
        price_book = PriceBook.from_config(settings, models_config)
        await price_book.load_openrouter_prices()

        results: list[_PingResult] = []
        for role_name in roles_to_ping:
            role_cfg = role_map[role_name]
            if settings.llm.mode == "stub":
                model_label = f"stub:{role_name}"
                provider = "stub"
            else:
                model_label = str(role_cfg.primary)
                provider = role_cfg.primary.provider
            results.append(
                await _ping_single_role(
                    role_name,
                    model_label=model_label,
                    provider=provider,
                    settings=settings,
                    limits=limits,
                    price_book=price_book,
                )
            )
        return results
    finally:
        if cache_enabled:
            disable_llm_cache()


@llm_app.command("ping")
def llm_ping(
    role: Annotated[
        str,
        typer.Option(
            "--role",
            help="Role name from config/models.yaml (default: 'intake') or 'all'.",
        ),
    ] = "intake",
) -> None:
    """Send one tiny prompt through the LLM factory and report latency, tokens, and cost."""
    settings = get_settings()
    try:
        results = asyncio.run(_run_llm_ping(role=role, settings=settings))
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    except (LLMError, BudgetExceededError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None

    total_cost = 0.0
    for item in results:
        total_cost += item.cost_usd
        line = (
            f"{item.role} | {item.model_label} | {item.latency_ms} ms | "
            f"tokens={item.input_tokens}/{item.output_tokens} | "
            f"cost=${item.cost_usd:.6f} | reply={item.reply}"
        )
        if item.trace_id is not None:
            line = f"{line} | trace_id={item.trace_id}"
        typer.echo(line)

    if len(results) > 1:
        typer.echo(f"Total ({len(results)} roles): cost=${total_cost:.6f}")
