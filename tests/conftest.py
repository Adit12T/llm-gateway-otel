from __future__ import annotations

import asyncio
import hashlib
import json

import httpx
import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.budget import Budget
from llm_gateway.config import parse_config
from llm_gateway.telemetry import Telemetry
from tests.fake_llm import FakeLLM

KEY = "test-client-key"
POOR_KEY = "poor-client-key"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def config_dict() -> dict:
    price = {"input_per_mtok": 1.0, "output_per_mtok": 10.0}
    return {
        "providers": {
            "primary": {"base_url": "http://primary.test/v1", "provider_name": "openai", "api_key_env": "LLMGW_TEST_KEY"},
            "backup": {"base_url": "http://backup.test:11434/v1", "provider_name": "ollama"},
        },
        "models": {
            "chat": {"targets": [{"provider": "primary", "model": "ok-a", "price": price}]},
            "resilient": {"timeout_s": 0.3, "targets": [{"provider": "primary", "model": "fail-500", "price": price},
                                                        {"provider": "primary", "model": "slow"},
                                                        {"provider": "backup", "model": "ok-b"}]},
            "stalled": {"timeout_s": 0.3, "targets": [{"provider": "primary", "model": "stall-body"},
                                                      {"provider": "backup", "model": "ok-b"}]},
            "rate-limited": {"targets": [{"provider": "primary", "model": "fail-429"}, {"provider": "backup", "model": "ok-b"}]},
            "broken": {"targets": [{"provider": "primary", "model": "fail-503"}, {"provider": "backup", "model": "fail-500"}]},
            "bad": {"targets": [{"provider": "primary", "model": "bad-400"}, {"provider": "backup", "model": "ok-b"}]},
        },
        "clients": [
            {"name": "exception-desk", "key_sha256": sha(KEY), "daily_budget_usd": 1.0},
            {"name": "poor-client", "key_sha256": sha(POOR_KEY), "daily_budget_usd": 0.00005},
        ],
    }


class StallingBody(httpx.AsyncByteStream):
    """A body that starts 2 seconds after the headers (a provider or proxy that stalls mid-response)."""

    def __init__(self, data: bytes):
        self.data = data

    async def __aiter__(self):
        await asyncio.sleep(2)
        yield self.data


class StallTransport(httpx.AsyncBaseTransport):
    """The fake LLM, except that model "stall-body" sends its headers at once and its body late.
    httpx.ASGITransport cannot do this: it returns only after the whole response is ready."""

    def __init__(self, inner: httpx.AsyncBaseTransport):
        self.inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if body.get("model") != "stall-body":
            return await self.inner.handle_async_request(request)
        if body.get("stream"):
            data, ctype = b'data: {"choices":[{"index":0,"delta":{"content":"late"}}]}\n\ndata: [DONE]\n\n', "text/event-stream"
        else:
            data, ctype = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "late"}}]}).encode(), "application/json"
        return httpx.Response(200, headers={"content-type": ctype}, stream=StallingBody(data))


class Harness:
    def __init__(self, monkeypatch, capture_content: bool = False):
        monkeypatch.setenv("LLMGW_TEST_KEY", "provider-secret")
        raw = config_dict()
        raw["capture_content"] = capture_content
        self.config = parse_config(raw)
        self.llm = FakeLLM()
        self.spans = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(self.spans))
        self.metrics = InMemoryMetricReader()
        tel = Telemetry(tracer_provider, MeterProvider(metric_readers=[self.metrics]))
        self.budget = Budget()
        http = httpx.AsyncClient(transport=StallTransport(httpx.ASGITransport(app=self.llm.app())))
        self.client = TestClient(create_app(self.config, http=http, tel=tel, budget=self.budget))

    def chat(self, model="chat", key=KEY, headers=None, **body):
        payload = {"model": model, "messages": [{"role": "user", "content": "Hi, my email is a@b.com"}], **body}
        return self.client.post("/v1/chat/completions", json=payload,
                                headers={"authorization": f"Bearer {key}", **(headers or {})})

    def finished(self, kind=None):
        spans = self.spans.get_finished_spans()
        return [s for s in spans if kind is None or s.kind == kind]

    def metric_points(self, name: str) -> list:
        points = []
        data = self.metrics.get_metrics_data()
        for rm in data.resource_metrics if data else ():
            for sm in rm.scope_metrics:
                for metric in sm.metrics:
                    if metric.name == name:
                        points += list(metric.data.data_points)
        return points


@pytest.fixture
def h(monkeypatch):
    harness = Harness(monkeypatch)
    with harness.client:
        yield harness
