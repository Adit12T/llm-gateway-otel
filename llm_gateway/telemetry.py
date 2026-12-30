"""OpenTelemetry setup and the GenAI semantic convention names used by the gateway.

The names follow the OpenTelemetry GenAI semantic conventions for OpenAI-compatible chat
completions, as published in open-telemetry/semantic-conventions-genai (docs/gen-ai/openai.md).
Every gen_ai.* name is at Development status and can still change. The newest release of the
conventions moves inference metrics to new names; when you upgrade, change them here only.
"""

from __future__ import annotations

import base64
import logging
import os

from opentelemetry import metrics, trace

from . import __version__

log = logging.getLogger("llm_gateway")

# Span and metric attributes (GenAI semantic conventions)
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_ID = "gen_ai.response.id"
FINISH_REASONS = "gen_ai.response.finish_reasons"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
REASONING_TOKENS = "gen_ai.usage.reasoning.output_tokens"
TIME_TO_FIRST_CHUNK = "gen_ai.response.time_to_first_chunk"
REQUEST_STREAM = "gen_ai.request.stream"
OUTPUT_TYPE = "gen_ai.output.type"
TOKEN_TYPE = "gen_ai.token.type"
INPUT_MESSAGES = "gen_ai.input.messages"      # opt-in content
OUTPUT_MESSAGES = "gen_ai.output.messages"    # opt-in content
ERROR_TYPE = "error.type"
SERVER_ADDRESS = "server.address"
SERVER_PORT = "server.port"

REQUEST_PARAMS = {  # OpenAI request field -> attribute
    "temperature": "gen_ai.request.temperature",
    "top_p": "gen_ai.request.top_p",
    "max_tokens": "gen_ai.request.max_tokens",
    "max_completion_tokens": "gen_ai.request.max_tokens",
    "frequency_penalty": "gen_ai.request.frequency_penalty",
    "presence_penalty": "gen_ai.request.presence_penalty",
    "seed": "gen_ai.request.seed",
}

# Gateway attributes (not part of the conventions)
GW_CLIENT = "gateway.client"
GW_ROUTE = "gateway.route"
GW_ATTEMPTS = "gateway.attempts"
GW_FALLBACK = "gateway.fallback"
GW_COST = "gateway.cost.usd"
GW_TARGET = "gateway.target"

# Langfuse attributes, set only when the Langfuse exporter is on. Tokens and model come from gen_ai.*.
LF_TRACE_NAME = "langfuse.trace.name"
LF_USER = "langfuse.user.id"
LF_COST = "langfuse.observation.cost_details"

# Histogram buckets. Duration: as listed for gen_ai.client.operation.duration in the conventions'
# gen-ai-metrics.md. Tokens: powers of 4, as in earlier versions of the conventions.
TOKEN_BUCKETS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
DURATION_BUCKETS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60]


class Telemetry:
    def __init__(self, tracer_provider=None, meter_provider=None, langfuse: bool = False):
        self.langfuse = langfuse
        tracer_provider = tracer_provider or trace.get_tracer_provider()
        meter_provider = meter_provider or metrics.get_meter_provider()
        self.tracer = tracer_provider.get_tracer("llm-gateway-otel", __version__)
        meter = meter_provider.get_meter("llm-gateway-otel", __version__)
        self.token_usage = meter.create_histogram(
            "gen_ai.client.token.usage", unit="{token}", description="Tokens used per model call",
            explicit_bucket_boundaries_advisory=TOKEN_BUCKETS)
        self.duration = meter.create_histogram(
            "gen_ai.client.operation.duration", unit="s", description="Duration of each model call",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS)
        self.cost = meter.create_counter("gateway.cost.usd", unit="{USD}", description="Estimated cost from the configured prices")
        self.requests = meter.create_counter("gateway.requests", unit="{request}", description="Gateway requests by outcome")
        self.fallbacks = meter.create_counter("gateway.fallbacks", unit="{fallback}", description="Moves to the next target after a failure")


def langfuse_from_env() -> dict | None:
    """Traces endpoint and headers for Langfuse, or None when it is not configured.

    LANGFUSE_SECRET_KEY with LANGFUSE_PROJECT_ID uses bearer authentication; with LANGFUSE_PUBLIC_KEY it uses
    basic authentication. LANGFUSE_HOST is the region or the self-hosted URL."""
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    project, public = os.environ.get("LANGFUSE_PROJECT_ID"), os.environ.get("LANGFUSE_PUBLIC_KEY")
    if not secret:
        return None
    host = os.environ.get("LANGFUSE_HOST")
    if not host or not (project or public):     # no default host: traces must not go to a region nobody chose
        log.warning("Langfuse is off: set LANGFUSE_HOST and LANGFUSE_PROJECT_ID (or LANGFUSE_PUBLIC_KEY).")
        return None
    headers = {"x-langfuse-ingestion-version": "4"}
    if project:
        headers |= {"Authorization": f"Bearer {secret}", "langfuse-project-id": project}
    else:
        headers["Authorization"] = "Basic " + base64.b64encode(f"{public}:{secret}".encode()).decode()
    return {"endpoint": f"{host.rstrip('/')}/api/public/otel/v1/traces", "headers": headers}


def setup_from_env(service_name: str) -> Telemetry:
    """Export over OTLP/HTTP when an OTEL_EXPORTER_OTLP_* endpoint is set, and send traces to Langfuse when
    LANGFUSE_* is set (both can be on). Otherwise telemetry is a no-op."""
    endpoints = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT")
    otlp = any(os.environ.get(name) for name in endpoints)
    langfuse = langfuse_from_env()
    if not otlp and not langfuse:
        log.warning("No OTEL_EXPORTER_OTLP_*ENDPOINT or LANGFUSE_* set: traces and metrics are not exported.")
        return Telemetry()

    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", service_name),
                                "service.version": __version__})
    tracer_provider = TracerProvider(resource=resource)
    if otlp:
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if langfuse:
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(**langfuse)))
    readers = [PeriodicExportingMetricReader(OTLPMetricExporter())] if otlp else []    # Langfuse takes traces, not metrics
    meter_provider = MeterProvider(resource=resource, metric_readers=readers)
    trace.set_tracer_provider(tracer_provider)
    metrics.set_meter_provider(meter_provider)
    return Telemetry(tracer_provider, meter_provider, langfuse=bool(langfuse))
