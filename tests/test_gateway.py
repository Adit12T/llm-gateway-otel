"""Client -> gateway -> fake OpenAI-compatible server, with in-memory OpenTelemetry exporters."""

from __future__ import annotations

import json

from opentelemetry.trace import SpanKind, StatusCode

from tests.conftest import POOR_KEY, Harness


def test_api_key_is_required(h):
    assert h.chat(key="wrong").status_code == 401
    assert h.client.get("/v1/models").status_code == 401
    assert h.llm.requests == []


def test_chat_passes_through_and_uses_the_provider_key(h):
    response = h.chat(temperature=0.2, max_tokens=50)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello world"
    assert response.headers["x-gateway-target"] == "primary/ok-a"
    sent = h.llm.headers[0]
    assert sent["authorization"] == "Bearer provider-secret"        # provider key from the environment
    assert "traceparent" in sent                                      # trace context goes to the provider too
    assert h.llm.requests[0]["model"] == "ok-a"                       # alias replaced by the real model


def test_client_span_follows_genai_conventions(h):
    h.chat(temperature=0.2, max_tokens=50, seed=7, stop="END", response_format={"type": "json_object"})
    (span,) = h.finished(SpanKind.CLIENT)
    a = span.attributes
    assert span.name == "chat ok-a"
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "openai"
    assert a["gen_ai.request.model"] == "ok-a"
    assert a["gen_ai.response.model"] == "ok-a-2026"
    assert a["gen_ai.response.id"] == "chatcmpl-1"
    assert a["gen_ai.usage.input_tokens"] == 12 and a["gen_ai.usage.output_tokens"] == 5
    assert a["gen_ai.usage.cache_read.input_tokens"] == 4
    assert tuple(a["gen_ai.response.finish_reasons"]) == ("stop",)
    assert a["gen_ai.request.temperature"] == 0.2 and a["gen_ai.request.max_tokens"] == 50 and a["gen_ai.request.seed"] == 7
    assert tuple(a["gen_ai.request.stop_sequences"]) == ("END",)
    assert a["gen_ai.output.type"] == "json"
    assert a["server.address"] == "primary.test" and a["server.port"] == 80
    assert "gen_ai.input.messages" not in a and "gen_ai.output.messages" not in a   # content is opt-in


def test_server_span_parents_the_client_span_and_joins_the_callers_trace(h):
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    h.chat(headers={"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"})
    (server,) = h.finished(SpanKind.SERVER)
    (client,) = h.finished(SpanKind.CLIENT)
    assert format(server.context.trace_id, "032x") == trace_id
    assert client.parent.span_id == server.context.span_id
    assert server.attributes["gateway.client"] == "exception-desk"
    assert server.attributes["gateway.route"] == "chat"
    assert server.attributes["gateway.attempts"] == 1 and server.attributes["gateway.fallback"] is False
    assert abs(server.attributes["gateway.cost.usd"] - (12 * 1.0 + 5 * 10.0) / 1e6) < 1e-12


def test_metrics_follow_genai_conventions(h):
    h.chat()
    tokens = {p.attributes["gen_ai.token.type"]: p for p in h.metric_points("gen_ai.client.token.usage")}
    assert tokens["input"].sum == 12 and tokens["output"].sum == 5
    assert tokens["input"].attributes["gen_ai.provider.name"] == "openai"
    assert tokens["input"].attributes["gen_ai.request.model"] == "ok-a"
    (duration,) = h.metric_points("gen_ai.client.operation.duration")
    assert duration.count == 1 and duration.attributes["gen_ai.operation.name"] == "chat"
    assert list(duration.explicit_bounds)[:3] == [0.01, 0.025, 0.05]
    (cost,) = h.metric_points("gateway.cost.usd")
    assert abs(cost.value - 6.2e-05) < 1e-12


def test_fallback_on_500_and_timeout(h):
    response = h.chat(model="resilient")
    assert response.status_code == 200
    assert response.headers["x-gateway-target"] == "backup/ok-b"
    assert response.headers["x-gateway-attempts"] == "3"
    first, second, third = sorted(h.finished(SpanKind.CLIENT), key=lambda s: s.start_time)
    assert first.attributes["error.type"] == "500" and first.status.status_code == StatusCode.ERROR
    assert second.attributes["error.type"] == "timeout"
    assert "error.type" not in third.attributes and third.attributes["gen_ai.provider.name"] == "ollama"
    (server,) = h.finished(SpanKind.SERVER)
    assert server.attributes["gateway.fallback"] is True
    assert sum(p.value for p in h.metric_points("gateway.fallbacks")) == 2
    errors = [p for p in h.metric_points("gen_ai.client.operation.duration") if "error.type" in p.attributes]
    assert {p.attributes["error.type"] for p in errors} == {"500", "timeout"}


def test_fallback_when_the_body_stalls_after_the_headers(h):
    """A provider that sends headers and then stalls must not hold the caller past timeout_s."""
    for stream in (False, True):
        response = h.chat(model="stalled", stream=stream)
        assert response.status_code == 200
        assert response.headers["x-gateway-target"] == "backup/ok-b"
    stalled = [s for s in h.finished(SpanKind.CLIENT) if s.attributes.get("error.type")]
    assert [s.attributes["error.type"] for s in stalled] == ["timeout", "timeout"]


def test_fallback_on_429(h):
    assert h.chat(model="rate-limited").headers["x-gateway-target"] == "backup/ok-b"


def test_400_is_returned_without_trying_another_provider(h):
    response = h.chat(model="bad")
    assert response.status_code == 400
    assert [r["model"] for r in h.llm.requests] == ["bad-400"]


def test_all_targets_failing_is_a_502_with_details(h):
    response = h.chat(model="broken")
    assert response.status_code == 502
    assert [a["error"] for a in response.json()["error"]["attempts"]] == ["HTTP 503", "HTTP 500"]
    (server,) = h.finished(SpanKind.SERVER)
    assert server.status.status_code == StatusCode.ERROR


def test_unknown_model_and_bad_body(h):
    assert h.chat(model="gpt-unknown").status_code == 404
    bad = h.client.post("/v1/chat/completions", content=b"{", headers={"authorization": "Bearer test-client-key"})
    assert bad.status_code == 400


def test_streaming_relays_chunks_and_records_usage(h):
    response = h.chat(stream=True)
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line[5:].strip() for line in response.text.splitlines() if line.startswith("data:")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "Hello world"
    assert all(c["choices"] for c in chunks)          # the usage-only chunk the gateway asked for is not passed on
    assert h.llm.requests[0]["stream_options"] == {"include_usage": True}
    (span,) = h.finished(SpanKind.CLIENT)
    assert span.attributes["gen_ai.request.stream"] is True
    assert span.attributes["gen_ai.usage.output_tokens"] == 5
    assert span.attributes["gen_ai.response.time_to_first_chunk"] >= 0
    assert tuple(span.attributes["gen_ai.response.finish_reasons"]) == ("stop",)


def test_streaming_keeps_usage_chunk_when_the_caller_asks(h):
    response = h.chat(stream=True, stream_options={"include_usage": True})
    chunks = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:") and "[DONE]" not in line]
    assert chunks[-1]["usage"]["completion_tokens"] == 5


def test_budget_blocks_after_the_limit(h):
    assert h.chat(key=POOR_KEY).status_code == 200      # 0.000062 USD spent; limit is 0.00005
    blocked = h.chat(key=POOR_KEY)
    assert blocked.status_code == 429 and blocked.json()["error"]["type"] == "budget_exceeded"
    assert len(h.llm.requests) == 1
    usage = h.client.get("/v1/usage", headers={"authorization": f"Bearer {POOR_KEY}"}).json()
    assert usage["client"] == "poor-client" and usage["spent_today_usd"] > usage["daily_budget_usd"]


def test_configured_budget_file_blocks_after_a_restart(tmp_path):
    from starlette.testclient import TestClient

    from llm_gateway.app import create_app
    from llm_gateway.budget import Budget
    from llm_gateway.config import parse_config
    from tests.conftest import POOR_KEY, config_dict

    config = parse_config({**config_dict(), "budget_db": str(tmp_path / "b.sqlite")})
    spent = Budget(path=tmp_path / "b.sqlite")
    spent.add("poor-client", 1.0)
    spent.close()
    response = TestClient(create_app(config)).post("/v1/chat/completions", headers={"authorization": f"Bearer {POOR_KEY}"},
                                                   json={"model": "chat", "messages": []})
    assert response.status_code == 429 and response.json()["error"]["spent_usd"] == 1.0


def test_models_lists_aliases(h):
    data = h.client.get("/v1/models", headers={"authorization": "Bearer test-client-key"}).json()["data"]
    assert [m["id"] for m in data] == ["chat", "resilient", "stalled", "rate-limited", "broken", "bad"]


def test_content_capture_is_opt_in(monkeypatch):
    harness = Harness(monkeypatch, capture_content=True)
    with harness.client:
        harness.chat()
    (span,) = harness.finished(SpanKind.CLIENT)
    assert "a@b.com" in span.attributes["gen_ai.input.messages"]
    assert "Hello world" in span.attributes["gen_ai.output.messages"]
