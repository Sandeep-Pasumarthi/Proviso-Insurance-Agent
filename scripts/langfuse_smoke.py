"""Send a single smoke-test span to Langfuse Cloud and print its trace ID."""

import sys

from proviso.config import get_settings
from proviso.observability import configure_logging, get_langfuse, shutdown_tracing


def main() -> int:
    """Emit one Langfuse smoke span and flush it before exiting."""
    settings = get_settings()
    configure_logging(settings)

    lf = get_langfuse(settings)
    if lf is None:
        print(
            "Langfuse tracing is disabled. Set real PROVISO_LANGFUSE__PUBLIC_KEY and "
            "PROVISO_LANGFUSE__SECRET_KEY values in .env and re-run.",
            file=sys.stderr,
        )
        return 1

    try:
        with lf.start_as_current_observation(
            as_type="span",
            name="proviso.m0_3.smoke",
            input={"check": "ok"},
        ) as span:
            span.update(output={"status": "sent"})
            trace_id = lf.get_current_trace_id()
            print(f"Trace ID: {trace_id}")
    finally:
        shutdown_tracing()

    print(f"Flushed smoke trace to {settings.langfuse.host} (env={settings.app.env})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
