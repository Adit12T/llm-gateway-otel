"""Client -> gateway -> fake Bedrock Runtime (Converse and ConverseStream)."""

from __future__ import annotations

import json

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from starlette.testclient import TestClient

from llm_gateway import bedrock
from llm_gateway.app import create_app
from llm_gateway.config import ConfigError, parse_config
from llm_gateway.telemetry import Telemetry
from tests.conftest import KEY, sha
from tests.fake_bedrock import FakeBedrock, text_stream
from tests.fake_llm import FakeLLM

ARN = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.demo-v1:0"
TOOL = {"type": "function", "function": {"name": "lookup", "description": "Find a PO", "parameters": {"type": "object"}}}


class Bedrock:
    def __init__(self, langfuse: bool = False):
        self.fake, self.backup, self.spans = FakeBedrock(), FakeLLM(), InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.spans))
        price = {"input_per_mtok": 1.0, "output_per_mtok": 10.0}
        names = ["ok", ARN, "tool", "throttled", "damaged", "cut", "fail-424", "fail-400"]
        models = {n: {"targets": [{"provider": "aws", "model": n, "price": price}, {"provider": "backup", "model": "ok-b"}]}
                  for n in names}
        models["only"] = {"targets": [{"provider": "aws", "model": "ok"}]}
        config = parse_config({
            "providers": {"aws": {"type": "bedrock", "base_url": "http://bedrock.test", "api_key_env": "BEDROCK_TEST_KEY"},
                          "backup": {"base_url": "http://backup.test/v1"}},
            "models": models, "clients": [{"name": "desk", "key_sha256": sha(KEY)}]})
        http = httpx.AsyncClient(mounts={"http://bedrock.test": httpx.ASGITransport(app=self.fake.app()),
                                         "http://backup.test": httpx.ASGITransport(app=self.backup.app())})
        self.client = TestClient(create_app(config, http=http, tel=Telemetry(provider, langfuse=langfuse)))

    def chat(self, model="ok", **body):
        return self.client.post("/v1/chat/completions", headers={"authorization": f"Bearer {KEY}"},
                                json={"model": model, "messages": [{"role": "user", "content": "Hi"}], **body})

    def span(self, kind=SpanKind.CLIENT):
        return next(s for s in self.spans.get_finished_spans() if s.kind == kind)


@pytest.fixture
def b(monkeypatch):
    monkeypatch.setenv("BEDROCK_TEST_KEY", "bedrock-secret")
    harness = Bedrock()
    with harness.client:
        yield harness


def chunks(response) -> list[dict]:
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:") and "[DONE]" not in line]


def test_chat_is_translated_both_ways(b):
    response = b.chat(temperature=0.1, max_tokens=50, stop="END")
    data = response.json()
    assert data["choices"] == [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello wörld"}}]
    assert data["id"] == "req-1" and data["object"] == "chat.completion"
    assert data["usage"]["prompt_tokens"] == 12        # 8 new + 4 cached
    assert b.fake.requests == [{"messages": [{"role": "user", "content": [{"text": "Hi"}]}],
                                "inferenceConfig": {"temperature": 0.1, "maxTokens": 50, "stopSequences": ["END"]}}]
    assert b.fake.headers[0]["authorization"] == "Bearer bedrock-secret"
    assert response.headers["x-gateway-cost-usd"] == "0.000062"


def test_span_has_the_genai_names_for_bedrock(b):
    b.chat()
    a = b.span().attributes
    assert a["gen_ai.provider.name"] == "aws.bedrock" and a["gen_ai.request.model"] == "ok"
    assert a["gen_ai.usage.input_tokens"] == 12 and a["gen_ai.usage.output_tokens"] == 5
    assert a["gen_ai.usage.cache_read.input_tokens"] == 4
    assert not any(key.startswith("langfuse.") for key in a)


def test_an_inference_profile_arn_is_one_path_segment(b):
    assert b.chat(model=ARN).status_code == 200
    assert b.fake.models == [ARN]


def test_stream_becomes_openai_chunks(b):
    response = b.chat(stream=True, stream_options={"include_usage": True})
    data = chunks(response)
    assert response.text.rstrip().endswith("data: [DONE]")
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in data if c["choices"]) == "Hello wörld"
    assert [c["choices"][0]["finish_reason"] for c in data if c["choices"]][-1] == "stop"
    assert data[-1]["usage"]["completion_tokens"] == 5
    assert b.span().attributes["gen_ai.usage.input_tokens"] == 12
    assert "stream_options" not in b.fake.requests[0]


def test_tools_round_trip(b):
    message = b.chat(model="tool", tools=[TOOL], tool_choice="required").json()["choices"][0]
    assert message["finish_reason"] == "tool_calls"
    call = message["message"]["tool_calls"][0]
    assert call["id"] == "t-1" and json.loads(call["function"]["arguments"]) == {"po": "7"}
    sent = b.fake.requests[0]["toolConfig"]
    assert sent["toolChoice"] == {"any": {}} and sent["tools"][0]["toolSpec"]["inputSchema"] == {"json": {"type": "object"}}

    streamed = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks(b.chat(model="tool", stream=True, tools=[TOOL]))
                if "tool_calls" in c["choices"][0]["delta"]]
    assert streamed[0]["id"] == "t-1" and {s["index"] for s in streamed} == {0}
    assert json.loads("".join(s["function"]["arguments"] for s in streamed)) == {"po": "7"}


def test_history_with_tool_results_alternates_roles():
    call = {"id": "t-1", "type": "function", "function": {"name": "lookup", "arguments": '{"po": "7"}'}}
    out = bedrock.to_converse({"tools": [TOOL], "messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Check PO 7"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "t-1", "content": "open"}, {"role": "user", "content": "And now?"}]})
    assert out["system"] == [{"text": "Be brief."}]
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "user"]
    assert out["messages"][1]["content"] == [{"toolUse": {"toolUseId": "t-1", "name": "lookup", "input": {"po": "7"}}}]
    assert out["messages"][2]["content"] == [{"toolResult": {"toolUseId": "t-1", "content": [{"text": "open"}]}},
                                             {"text": "And now?"}]


def test_image_parts():
    def user(url):
        return {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}
    out = bedrock.to_converse(user("data:image/png;base64,aGk="))
    assert out["messages"][0]["content"] == [{"image": {"format": "png", "source": {"bytes": "aGk="}}}]
    for bad in ("https://example.com/a.png", "data:image/png;base64,%%%"):
        with pytest.raises(bedrock.Unsupported):
            bedrock.to_converse(user(bad))


@pytest.mark.parametrize("model,error", [("throttled", "throttlingException"), ("damaged", "invalid_event_stream")])
def test_stream_error_before_the_first_chunk_falls_back(b, model, error):
    response = b.chat(model=model, stream=True)
    assert response.headers["x-gateway-target"] == "backup/ok-b"
    assert b.span().attributes["error.type"] == error


def test_stream_that_ends_early_is_an_error(b):
    with pytest.raises(bedrock.StreamError):
        b.chat(model="cut", stream=True)
    assert b.span().attributes["error.type"] == "incomplete_stream"


def test_model_error_424_falls_back_and_400_does_not(b):
    assert b.chat(model="fail-424").headers["x-gateway-target"] == "backup/ok-b"
    response = b.chat(model="fail-400")
    assert response.status_code == 400
    assert response.json()["error"] == {"message": "model error", "type": "invalid_request_error"}


def test_a_request_bedrock_cannot_serve_goes_to_the_next_target(b):
    wants_json = {"response_format": {"type": "json_object"}}
    assert b.chat(**wants_json).headers["x-gateway-target"] == "backup/ok-b"
    alone = b.chat(model="only", **wants_json)
    assert alone.status_code == 400 and "response_format" in alone.json()["error"]["attempts"][0]["error"]
    assert b.fake.requests == []


def test_event_stream_decoder_takes_any_split():
    data = b"".join(text_stream())
    whole = list(bedrock.EventStream().feed(data))
    decoder = bedrock.EventStream()
    assert [item for i in range(len(data)) for item in decoder.feed(data[i:i + 1])] == whole
    assert [headers[":event-type"] for headers, _ in whole][-1] == "metadata"


def test_provider_type_is_checked():
    with pytest.raises(ConfigError, match="type"):
        parse_config({"providers": {"x": {"base_url": "http://x", "type": "vertex"}}})


def test_langfuse_labels_are_on_both_spans(monkeypatch):
    monkeypatch.setenv("BEDROCK_TEST_KEY", "bedrock-secret")
    harness = Bedrock(langfuse=True)
    with harness.client:
        harness.chat()
    for kind in (SpanKind.CLIENT, SpanKind.SERVER):
        assert harness.span(kind).attributes["langfuse.trace.name"] == "gateway ok"
        assert harness.span(kind).attributes["langfuse.user.id"] == "desk"
    assert json.loads(harness.span().attributes["langfuse.observation.cost_details"]) == {"total": pytest.approx(6.2e-05)}
