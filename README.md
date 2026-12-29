# llm-gateway-otel

[![CI](https://github.com/Adit12T/llm-gateway-otel/actions/workflows/ci.yml/badge.svg)](https://github.com/Adit12T/llm-gateway-otel/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

An OpenAI-compatible LLM gateway. Applications send `/v1/chat/completions` requests to one place, and the gateway
routes them to a provider (OpenAI, Azure OpenAI, local Ollama, or any OpenAI-compatible server), falls back to the next
provider when one fails, stops a client at its daily budget, and records every call as OpenTelemetry traces and metrics
named after the [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai).

![Grafana dashboard: cost, requests, latency, tokens, fallbacks, errors](docs/images/grafana-dashboard.png)

![A trace in Jaeger: the first provider fails with 500, the gateway falls back](docs/images/jaeger-trace.png)

## Results

| Check | Result |
|---|---|
| Test suite (`pytest`) | 25 tests, all pass; spans and metrics are checked with in-memory OpenTelemetry exporters |
| Docker stack (`examples/smoke.sh`, CI job `stack`) | gateway + mock LLM + Jaeger + Prometheus + Grafana: fallbacks, streams and 401 checked; every dashboard metric present in Prometheus; spans with `gen_ai.*` attributes present in Jaeger; dashboard provisioned; the spend is the same after the gateway container is replaced |
| Mutation check | removing the fallback fails 3 tests; dropping stream usage fails 1 test |

The screenshots above come from that stack with the mock LLM, so the numbers are demo numbers.

## What it does

| Feature | Details |
|---|---|
| One endpoint, many providers | Clients ask for an alias (`triage`); the config maps it to an ordered list of provider + model targets |
| Fallback | On a timeout, a connection error, or HTTP 408, 409, 429, 500, 502, 503, 504 the next target is tried. Other 4xx errors are returned at once, because another provider would get the same bad request. A stream falls back only before its first byte is sent |
| Daily budgets | Each client has an optional USD limit per UTC day, from the prices you configure. Over the limit: HTTP 429 `budget_exceeded`. `GET /v1/usage` shows a client its own spend. With `budget_db` the spend is in a SQLite file and survives a restart |
| Traces | A SERVER span per request (`gateway <alias>`) and a CLIENT span per model call (`chat <model>`), joined to the caller's trace through `traceparent`, which is also passed on to the provider |
| Metrics | `gen_ai.client.token.usage`, `gen_ai.client.operation.duration`, plus `gateway.cost.usd`, `gateway.requests`, `gateway.fallbacks` |
| Privacy | Prompts and answers are not recorded unless `capture_content: true`. Provider keys come from environment variables; client keys are stored as SHA-256 hashes |

### Span attributes

| Attribute | Example |
|---|---|
| `gen_ai.operation.name`, `gen_ai.provider.name` | `chat`, `openai` |
| `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.response.id` | `gpt-5-mini`, `gpt-5-mini-2026...`, `chatcmpl-...` |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.reasoning.output_tokens` | token counts |
| `gen_ai.request.temperature`, `max_tokens`, `top_p`, `seed`, `stop_sequences`, `frequency_penalty`, `presence_penalty`, `stream` | from the request |
| `gen_ai.response.finish_reasons`, `gen_ai.response.time_to_first_chunk`, `gen_ai.output.type` | `["stop"]`, seconds (streams), `json` |
| `server.address`, `server.port`, `error.type` | provider host; `500`, `429`, `timeout` on a failed attempt |
| `gateway.client`, `gateway.route`, `gateway.target`, `gateway.attempts`, `gateway.fallback`, `gateway.cost.usd` | gateway-specific |

The `gen_ai.*` names are at **Development** status in the conventions and can change. They follow the OpenAI chat
completions page of `semantic-conventions-genai`. The newest convention release moves inference metrics to new names;
all names are in one file, `llm_gateway/telemetry.py`, so an upgrade is a change in one place.

## Quick start: the whole stack in Docker (no API key)

```bash
git clone https://github.com/Adit12T/llm-gateway-otel && cd llm-gateway-otel
docker compose up -d --build --wait
./examples/smoke.sh
```

| Service | Address | Use |
|---|---|---|
| Gateway | `http://127.0.0.1:8100/v1` | OpenAI-compatible endpoint; demo key `demo-key` |
| Grafana | `http://127.0.0.1:3000/d/llm-gateway-otel` | Dashboard (anonymous view) |
| Jaeger | `http://127.0.0.1:16686` | Traces: search for service `llm-gateway-otel` |
| Prometheus | `http://127.0.0.1:9090` | Metrics (received over OTLP) |

The mock LLM picks its behaviour from the model name, so `triage` always fails on its first target and falls back.
`docker compose down -v` stops everything.

## Use it with real providers

1. `pip install -e .`
2. `cp config.example.yaml config.yaml` and edit the providers, model aliases and prices.
3. Make a key for each client (for example `openssl rand -hex 32`), run `llm-gateway hash-key`, and put the hash in `clients[].key_sha256`.
4. Set the provider keys, for example `export OPENAI_API_KEY=...`.
5. `llm-gateway --config config.yaml check` lists the aliases and warns about missing keys.
6. Send telemetry somewhere, for example to a local collector: `export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`.
7. `llm-gateway --config config.yaml serve --port 8100`
8. Point any OpenAI client at it:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8100/v1", api_key="<client key>")
client.chat.completions.create(model="triage", messages=[{"role": "user", "content": "Classify this exception"}])
```

Without an `OTEL_EXPORTER_OTLP_*ENDPOINT` the gateway runs, but nothing is exported. Standard `OTEL_*` variables
(`OTEL_SERVICE_NAME`, `OTEL_METRIC_EXPORT_INTERVAL`, ...) work as usual.

## Configuration

| Key | Meaning |
|---|---|
| `providers.<name>.base_url` | OpenAI-compatible base URL (ends in `/v1`). `${VAR}` and `${VAR:-default}` are replaced from the environment |
| `providers.<name>.provider_name` | Value for `gen_ai.provider.name` (`openai`, `azure.ai.openai`, `ollama`, ...) |
| `providers.<name>.api_key_env` | Environment variable that holds the provider key |
| `models.<alias>.targets[]` | `provider`, `model`, optional `price: {input_per_mtok, output_per_mtok}` in USD |
| `models.<alias>.timeout_s` | Seconds for one target before the next one is tried (default 60). It covers the whole response, or the first line of a stream, so a provider that sends headers and then stalls also falls back |
| `clients[]` | `name`, `key_sha256`, optional `daily_budget_usd` |
| `budget_db` | SQLite file for the daily spend. Without it, a restart resets the budgets. Gateways on one machine can share the file |
| `capture_content` | `true` records prompts and answers on spans (default `false`) |

Costs are estimates from your configured prices, not from provider invoices.

## Endpoints

| Method and path | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat completion, JSON or streaming (`stream: true`). Response headers `x-gateway-target`, `x-gateway-attempts`, `x-gateway-cost-usd` |
| `GET /v1/models` | The model aliases |
| `GET /v1/usage` | The calling client's spend today and its budget |
| `GET /healthz` | Health check (no key) |

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

| File | What it covers |
|---|---|
| `tests/test_gateway.py` | Keys, provider key and `traceparent` forwarding, every span attribute, parent/child spans and trace joining, metrics and buckets, fallback on 500 / 429 / timeout / a body that stalls after the headers, no retry on 400, all targets failing, streaming (relay, usage, time to first chunk), budgets (also after a restart), content capture |
| `tests/test_units.py` | Cost, daily budget reset, config validation, environment expansion |
| `examples/smoke.sh` | The Docker stack end to end (CI job `stack`) |

## Layout

```
llm_gateway/
  app.py         endpoints, routing, fallback, streaming relay
  telemetry.py   GenAI convention names, instruments, OTLP setup
  config.py      config loading and validation
  budget.py      daily spend per client
  __main__.py    command line: serve, check, hash-key
deploy/          Prometheus config, Grafana datasource and dashboard
examples/        demo config and the stack smoke test
tests/           pytest suite and the mock LLM (tests/fake_llm.py)
docs/images/     screenshots
```

## Limits

- Chat completions only (no embeddings, Responses API or tool execution); tool-call fields pass through unchanged.
- Gateways on different machines do not share budgets. SQLite needs a local disk, not a network share.
- A stream that the client stops early has no usage data from the provider, so its cost is not counted.
- A budget is checked before a request, so the request that crosses the limit is allowed to finish.
- Jaeger 2.23 serves its query API as v3 only, which Grafana's Jaeger datasource does not use; traces are viewed in the Jaeger UI.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright © 2026 Aditya Tripathi.
