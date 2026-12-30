"""The gateway: an OpenAI-compatible /v1/chat/completions endpoint with routing, fallbacks, budgets and telemetry."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
from opentelemetry import propagate, trace
from opentelemetry.trace import SpanKind, Status, StatusCode
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route as Path

from . import bedrock
from . import telemetry as T
from .budget import Budget
from .config import Client, Config, Provider, Target

RETRY_STATUS = {408, 409, 424, 429, 500, 502, 503, 504}   # move to the next target on these (424: Bedrock model error)


def error(status: int, message: str, kind: str, **extra) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, **extra}}, status_code=status)


class Attempt:
    """One call to one target, with its CLIENT span."""

    def __init__(self, gw: "Gateway", parent_ctx, target: Target, provider: Provider, body: dict, stream: bool,
                 labels: dict | None = None):
        self.gw, self.target, self.provider, self.stream = gw, target, provider, stream
        self.started = time.monotonic()
        host, port = provider.server
        self.base = {T.OPERATION: "chat", T.PROVIDER: provider.provider_name, T.REQUEST_MODEL: target.model,
                     T.SERVER_ADDRESS: host, T.SERVER_PORT: port}
        attributes = dict(self.base)
        for field, name in T.REQUEST_PARAMS.items():
            if isinstance(body.get(field), (int, float)) and not isinstance(body.get(field), bool):
                attributes[name] = body[field]
        if isinstance(body.get("stop"), (str, list)):
            attributes["gen_ai.request.stop_sequences"] = [body["stop"]] if isinstance(body["stop"], str) else body["stop"]
        if stream:
            attributes[T.REQUEST_STREAM] = True
        fmt = (body.get("response_format") or {}).get("type")
        if fmt in ("json_object", "json_schema"):
            attributes[T.OUTPUT_TYPE] = "json"
        if gw.config.capture_content:
            attributes[T.INPUT_MESSAGES] = json.dumps(body.get("messages") or [], ensure_ascii=False)
        attributes[T.GW_TARGET] = f"{target.provider}/{target.model}"
        attributes.update(labels or {})
        self.span = gw.tel.tracer.start_span(f"chat {target.model}", context=parent_ctx, kind=SpanKind.CLIENT, attributes=attributes)
        self.input_tokens = self.output_tokens = 0
        self.response_model: str | None = None

    def finish(self, error_type: str | None = None, response: dict | None = None, usage: dict | None = None,
               finish_reasons: list[str] | None = None, ttfc: float | None = None, output: str | None = None) -> float:
        span, metric_attrs = self.span, dict(self.base)
        if response:
            if response.get("id"):
                span.set_attribute(T.RESPONSE_ID, response["id"])
            if response.get("model"):
                self.response_model = response["model"]
                span.set_attribute(T.RESPONSE_MODEL, response["model"])
                metric_attrs[T.RESPONSE_MODEL] = response["model"]
        if usage:
            self.input_tokens = int(usage.get("prompt_tokens") or 0)
            self.output_tokens = int(usage.get("completion_tokens") or 0)
            span.set_attribute(T.INPUT_TOKENS, self.input_tokens)
            span.set_attribute(T.OUTPUT_TOKENS, self.output_tokens)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if cached:
                span.set_attribute(T.CACHE_READ_TOKENS, int(cached))
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if reasoning:
                span.set_attribute(T.REASONING_TOKENS, int(reasoning))
            self.gw.tel.token_usage.record(self.input_tokens, {**metric_attrs, T.TOKEN_TYPE: "input"})
            self.gw.tel.token_usage.record(self.output_tokens, {**metric_attrs, T.TOKEN_TYPE: "output"})
        if finish_reasons:
            span.set_attribute(T.FINISH_REASONS, finish_reasons)
        if ttfc is not None:
            span.set_attribute(T.TIME_TO_FIRST_CHUNK, ttfc)
        if output is not None and self.gw.config.capture_content:
            span.set_attribute(T.OUTPUT_MESSAGES, output)
        cost = self.target.cost(self.input_tokens, self.output_tokens) if not error_type else 0.0
        if cost:
            span.set_attribute(T.GW_COST, cost)
            if self.gw.tel.langfuse:
                span.set_attribute(T.LF_COST, json.dumps({"total": cost}))
        if error_type:
            span.set_attribute(T.ERROR_TYPE, error_type)
            span.set_status(Status(StatusCode.ERROR, error_type))
            metric_attrs[T.ERROR_TYPE] = error_type
        self.gw.tel.duration.record(time.monotonic() - self.started, metric_attrs)
        span.end()
        return cost


class Gateway:
    def __init__(self, config: Config, http: httpx.AsyncClient | None = None, tel: T.Telemetry | None = None,
                 budget: Budget | None = None):
        self.config = config
        self.http = http or httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5))
        self.tel = tel or T.Telemetry()
        self.budget = budget or Budget(path=config.budget_db)

    def authenticate(self, request: Request) -> Client | None:
        header = request.headers.get("authorization", "")
        return self.config.client_for_key(header[7:].strip()) if header.lower().startswith("bearer ") else None

    async def chat(self, request: Request) -> Response:
        client = self.authenticate(request)
        if client is None:
            return error(401, "missing or unknown API key", "authentication_error")
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return error(400, "body must be JSON", "invalid_request_error")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return error(400, "body needs a 'messages' list", "invalid_request_error")
        route = self.config.routes.get(str(body.get("model")))
        if route is None:
            return error(404, f"unknown model {body.get('model')!r}; ask GET /v1/models", "not_found_error")
        if self.budget.exceeded(client.name, client.daily_budget_usd):
            self.tel.requests.add(1, {T.GW_CLIENT: client.name, T.GW_ROUTE: route.alias, "outcome": "budget_exceeded"})
            return error(429, f"daily budget of {client.daily_budget_usd} USD reached", "budget_exceeded",
                         spent_usd=round(self.budget.spent(client.name), 6))

        stream = bool(body.get("stream"))
        wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        parent = propagate.extract(request.headers)   # joins the caller's trace when it sends traceparent
        # Langfuse filters on each observation, so the trace name and user go on every span
        labels = {T.LF_TRACE_NAME: f"gateway {route.alias}", T.LF_USER: client.name} if self.tel.langfuse else {}
        server = self.tel.tracer.start_span(f"gateway {route.alias}", context=parent, kind=SpanKind.SERVER,
                                            attributes={**labels, T.GW_CLIENT: client.name, T.GW_ROUTE: route.alias,
                                                        "http.request.method": "POST", "url.path": "/v1/chat/completions"})
        ctx = trace.set_span_in_context(server)
        failures: list[dict] = []

        for number, target in enumerate(route.targets, start=1):
            provider = self.config.providers[target.provider]
            if number > 1:
                self.tel.fallbacks.add(1, {T.GW_ROUTE: route.alias, T.GW_TARGET: f"{target.provider}/{target.model}"})
            is_bedrock = provider.type == "bedrock"
            payload = {**body, "model": target.model}
            if stream:
                payload["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
            attempt = Attempt(self, ctx, target, provider, body, stream, labels)
            endpoint = f"{provider.base_url}/chat/completions"
            if is_bedrock:
                endpoint = bedrock.url(provider.base_url, target.model, stream)
                try:
                    payload = bedrock.to_converse(body)
                except bedrock.Unsupported as exc:
                    attempt.finish("unsupported_request")
                    failures.append({"target": f"{target.provider}/{target.model}", "error": f"unsupported: {exc}"})
                    continue
            headers = {"content-type": "application/json"}
            if provider.api_key:
                headers["authorization"] = f"Bearer {provider.api_key}"
            propagate.inject(headers, context=trace.set_span_in_context(attempt.span))
            upstream = self.http.build_request("POST", endpoint, json=payload, headers=headers)
            deadline = time.monotonic() + route.timeout_s   # one budget for headers and body (first line, for a stream)
            try:
                response = await asyncio.wait_for(self.http.send(upstream, stream=True), timeout=route.timeout_s)
            except asyncio.TimeoutError:
                attempt.finish("timeout")
                failures.append({"target": f"{target.provider}/{target.model}", "error": "timeout"})
                continue
            except httpx.HTTPError as exc:
                attempt.finish(type(exc).__name__)
                failures.append({"target": f"{target.provider}/{target.model}", "error": type(exc).__name__})
                continue

            if response.status_code in RETRY_STATUS:
                await response.aclose()
                attempt.finish(str(response.status_code))
                failures.append({"target": f"{target.provider}/{target.model}", "error": f"HTTP {response.status_code}"})
                continue
            if response.status_code >= 400:   # the request itself is wrong: another provider will not fix it
                try:
                    content = await asyncio.wait_for(response.aread(), timeout=max(0.0, deadline - time.monotonic()))
                except (asyncio.TimeoutError, httpx.HTTPError):
                    content = b""
                await response.aclose()
                if is_bedrock:
                    content = bedrock.error_body(content)
                attempt.finish(str(response.status_code))
                self._end(server, client, route.alias, number, response.status_code, 0.0, "client_error")
                return Response(content, status_code=response.status_code, media_type=response.headers.get("content-type"))

            gw_headers = {"x-gateway-target": f"{target.provider}/{target.model}", "x-gateway-attempts": str(number)}
            lines = None
            if stream:
                lines = bedrock.sse_lines(response, target.model) if is_bedrock else response.aiter_lines()
            try:   # a provider can send headers at once and then stall: nothing has reached the caller yet
                if stream:
                    first = await asyncio.wait_for(anext(lines), timeout=max(0.0, deadline - time.monotonic()))
                else:
                    content = await asyncio.wait_for(response.aread(), timeout=max(0.0, deadline - time.monotonic()))
            except (asyncio.TimeoutError, httpx.HTTPError, StopAsyncIteration) as exc:
                await response.aclose()
                kind = {asyncio.TimeoutError: "timeout", StopAsyncIteration: "empty_response"}.get(
                    type(exc), getattr(exc, "error_type", type(exc).__name__))
                attempt.finish(kind)
                failures.append({"target": f"{target.provider}/{target.model}", "error": kind})
                continue
            if stream:
                return StreamingResponse(self._relay(response, attempt, server, client, route.alias, number, wants_usage,
                                                     lines, first),
                                         media_type="text/event-stream", headers=gw_headers)
            await response.aclose()
            try:
                data = json.loads(content)
                if is_bedrock:
                    data = bedrock.from_converse(data, target.model, response.headers.get("x-amzn-requestid"))
            except (ValueError, KeyError, TypeError, AttributeError):
                attempt.finish("invalid_response")
                failures.append({"target": f"{target.provider}/{target.model}", "error": "invalid_response"})
                continue
            reasons = [c.get("finish_reason") for c in data.get("choices") or [] if c.get("finish_reason")]
            output = json.dumps([c.get("message") for c in data.get("choices") or []], ensure_ascii=False)
            cost = attempt.finish(response=data, usage=data.get("usage"), finish_reasons=reasons, output=output)
            self._charge(client, target, attempt, cost)
            self._end(server, client, route.alias, number, 200, cost, "ok")
            return JSONResponse(data, headers={**gw_headers, "x-gateway-cost-usd": f"{cost:.6f}"})

        if all(f["error"].startswith("unsupported: ") for f in failures):    # the request is the problem, not a provider
            self._end(server, client, route.alias, len(route.targets), 400, 0.0, "client_error")
            return error(400, "no target of this model supports the request", "invalid_request_error", attempts=failures)
        self._end(server, client, route.alias, len(route.targets), 502, 0.0, "all_targets_failed")
        return error(502, "every target for this model failed", "upstream_error", attempts=failures)

    async def _relay(self, response: httpx.Response, attempt: Attempt, server, client: Client, alias: str,
                     attempts: int, wants_usage: bool, lines, first: str):
        first_chunk = None
        usage = meta = None
        reasons: list[str] = []
        error_type = None

        async def all_lines():
            yield first
            async for rest in lines:
                yield rest

        try:
            async for line in all_lines():
                if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                    try:
                        chunk = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        chunk = None
                    if isinstance(chunk, dict):
                        meta = meta or chunk
                        choices = chunk.get("choices") or []
                        if first_chunk is None and choices:
                            first_chunk = time.monotonic() - attempt.started
                        reasons += [c["finish_reason"] for c in choices if c.get("finish_reason")]
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                            if not choices and not wants_usage:
                                continue   # the gateway asked for usage; the caller did not
                yield (line + "\n").encode("utf-8")
        except (httpx.HTTPError, asyncio.CancelledError) as exc:
            error_type = "cancelled" if isinstance(exc, asyncio.CancelledError) else getattr(exc, "error_type", type(exc).__name__)
            raise
        finally:
            await response.aclose()
            cost = attempt.finish(error_type, response=meta, usage=usage, finish_reasons=reasons, ttfc=first_chunk)
            if not error_type:
                self._charge(client, attempt.target, attempt, cost)
            self._end(server, client, alias, attempts, 200 if not error_type else 499, cost, error_type or "ok")

    def _charge(self, client: Client, target: Target, attempt: Attempt, cost: float) -> None:
        self.budget.add(client.name, cost)
        if cost:
            self.tel.cost.add(cost, {T.GW_CLIENT: client.name, T.REQUEST_MODEL: target.model,
                                     T.PROVIDER: attempt.provider.provider_name})

    def _end(self, server, client: Client, alias: str, attempts: int, status: int, cost: float, outcome: str) -> None:
        server.set_attribute(T.GW_ATTEMPTS, attempts)
        server.set_attribute(T.GW_FALLBACK, attempts > 1)
        server.set_attribute(T.GW_COST, cost)
        server.set_attribute("http.response.status_code", status)
        if status >= 500:
            server.set_status(Status(StatusCode.ERROR, outcome))
        server.end()
        self.tel.requests.add(1, {T.GW_CLIENT: client.name, T.GW_ROUTE: alias, "outcome": outcome})


def create_app(config: Config, http: httpx.AsyncClient | None = None, tel: T.Telemetry | None = None,
               budget: Budget | None = None) -> Starlette:
    gw = Gateway(config, http, tel, budget)

    async def models(request: Request) -> Response:
        if gw.authenticate(request) is None:
            return error(401, "missing or unknown API key", "authentication_error")
        return JSONResponse({"object": "list", "data": [{"id": a, "object": "model", "owned_by": "llm-gateway-otel"}
                                                        for a in config.routes]})

    async def usage(request: Request) -> Response:
        client = gw.authenticate(request)
        if client is None:
            return error(401, "missing or unknown API key", "authentication_error")
        return JSONResponse({"client": client.name, "spent_today_usd": round(gw.budget.spent(client.name), 6),
                             "daily_budget_usd": client.daily_budget_usd})

    async def health(_: Request) -> Response:
        return JSONResponse({"status": "ok"})

    app = Starlette(routes=[Path("/v1/chat/completions", gw.chat, methods=["POST"]), Path("/v1/models", models),
                            Path("/v1/usage", usage), Path("/healthz", health)])
    app.state.gateway = gw
    return app
