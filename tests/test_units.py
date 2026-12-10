from __future__ import annotations

from datetime import date

import pytest

from llm_gateway.budget import Budget
from llm_gateway.config import ConfigError, Target, parse_config
from tests.conftest import KEY, config_dict, sha


def test_cost_uses_prices_per_million_tokens():
    assert Target("p", "m", input_per_mtok=2.5, output_per_mtok=10).cost(1_000_000, 100_000) == 3.5
    assert Target("p", "m").cost(5000, 5000) == 0.0


def test_budget_resets_each_day():
    day = [date(2026, 12, 10)]
    budget = Budget(today=lambda: day[0])
    budget.add("c", 0.6)
    budget.add("c", 0.5)
    assert budget.exceeded("c", 1.0) and not budget.exceeded("c", None)
    day[0] = date(2026, 12, 11)
    assert budget.spent("c") == 0.0


def test_config_validation():
    config = parse_config(config_dict())
    assert config.client_for_key(KEY).name == "exception-desk"
    assert config.client_for_key("nope") is None
    assert config.providers["backup"].server == ("backup.test", 11434)

    raw = config_dict()
    for broken, message in [
        ({**raw, "providers": {}}, "at least one provider"),
        ({**raw, "providers": {"x": {}}}, "base_url"),
        ({**raw, "models": {"a": {"targets": [{"provider": "ghost", "model": "m"}]}}}, "unknown provider"),
        ({**raw, "models": {"a": {"targets": []}}}, "at least one target"),
        ({**raw, "clients": [{"name": "c", "key_sha256": "short"}]}, "64 hex"),
        ({**raw, "clients": []}, "at least one client"),
    ]:
        with pytest.raises(ConfigError, match=message):
            parse_config(broken)
    assert parse_config({**raw, "clients": [{"name": "c", "key_sha256": sha("k")}]}).clients[0].daily_budget_usd is None


def test_env_expansion(monkeypatch, tmp_path):
    from llm_gateway.config import expand_env, load_config

    monkeypatch.setenv("LLMGW_URL", "http://mock:9100/v1")
    monkeypatch.delenv("LLMGW_MISSING", raising=False)
    assert expand_env("a ${LLMGW_URL} b ${LLMGW_MISSING:-x}") == "a http://mock:9100/v1 b x"
    with pytest.raises(ConfigError, match="LLMGW_MISSING"):
        expand_env("${LLMGW_MISSING}")
    path = tmp_path / "c.yaml"
    path.write_text("providers: {p: {base_url: '${LLMGW_URL}'}}\nmodels: {m: {targets: [{provider: p, model: x}]}}\n"
                    f"clients: [{{name: c, key_sha256: {sha('k')}}}]\n")
    assert load_config(path).providers["p"].base_url == "http://mock:9100/v1"
