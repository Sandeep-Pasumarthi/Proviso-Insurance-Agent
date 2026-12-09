"""Optional live smoke test calling OpenRouter once on the cheap ``dev`` profile."""

from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from proviso.config import load_limits_config, load_models_config, load_settings
from proviso.llm import CostMeter, PriceBook, get_chat_model

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CONFIG_DIR = REPO_ROOT / "config"


@pytest.mark.live
async def test_live_ping_intake_dev_profile() -> None:
    env_file = REPO_ROOT / ".env"
    settings = load_settings(
        _env_file=env_file if env_file.is_file() else None,
        llm={"mode": "live", "profile": "dev", "config_dir": REPO_CONFIG_DIR},
    )
    key = settings.openrouter.api_key
    if key is None or "replace-me" in key.get_secret_value().lower():
        pytest.skip("PROVISO_OPENROUTER__API_KEY not configured for live test.")

    models_cfg = load_models_config(REPO_CONFIG_DIR)
    limits = load_limits_config(REPO_CONFIG_DIR)
    price_book = PriceBook.from_config(settings, models_cfg)
    await price_book.load_openrouter_prices()

    model = get_chat_model("intake", settings=settings)
    meter = CostMeter.for_run(settings, limits, price_book)
    cfg: RunnableConfig = {"callbacks": [meter.callback]}

    reply = await model.ainvoke([HumanMessage(content="Reply with exactly: pong")], config=cfg)

    assert "pong" in str(reply.content).lower()
    assert meter.call_count == 1
    assert 0.0 < meter.spent_usd < 0.001
