#!/usr/bin/env bash
# Checks the running Docker stack end to end: requests through the gateway, then the traces in Jaeger,
# the metrics in Prometheus and the dashboard in Grafana. Run after `docker compose up -d --build --wait`.
set -euo pipefail

GW=http://127.0.0.1:8100
PROM=http://127.0.0.1:9090
JAEGER=http://127.0.0.1:16686
GRAFANA=http://127.0.0.1:3000
AUTH='authorization: Bearer demo-key'

fail() { echo "FAIL: $*"; exit 1; }
wait_for() { for _ in $(seq 1 60); do curl -fs -o /dev/null "$1" && return 0; sleep 1; done; fail "timeout waiting for $1"; }

wait_for "$GW/healthz"; wait_for "$PROM/-/ready"; wait_for "$GRAFANA/api/health"

echo "== Requests through the gateway"
for i in 1 2 3; do
  out=$(curl -fs -D - "$GW/v1/chat/completions" -H "$AUTH" -H 'content-type: application/json' \
        -d '{"model":"triage","messages":[{"role":"user","content":"Classify claim exception X-001"}]}')
  echo "$out" | grep -qi 'x-gateway-target: backup/ok-local' || fail "triage did not fall back"
  # Read the whole stream first: with pipefail, `curl | grep -q` fails when grep exits before curl is done.
  stream=$(curl -sN -w '\nHTTP %{http_code}' "$GW/v1/chat/completions" -H "$AUTH" -H 'content-type: application/json' \
       -d '{"model":"drafting","stream":true,"messages":[{"role":"user","content":"Draft a carrier email"}]}') || true
  echo "$stream" | grep -q '\[DONE\]' || fail "stream did not finish: $(echo "$stream" | tail -c 400)"
done
code=$(curl -s -o /dev/null -w '%{http_code}' "$GW/v1/chat/completions" -H 'content-type: application/json' -d '{}')
[ "$code" = 401 ] || fail "request without a key got $code"
echo "   3 fallbacks, 3 streams, 401 without a key"

echo "== Metrics in Prometheus (waiting for the next export)"
query() { curl -fs "$PROM/api/v1/query" --data-urlencode "query=$1"; }
for _ in $(seq 1 30); do
  query 'gateway_requests_total' | grep -q '"result":\[{' && break; sleep 2
done
echo "   series names found:"
curl -fs "$PROM/api/v1/label/__name__/values" | python3 -c 'import json,sys; [print("     ", n) for n in json.load(sys.stdin)["data"] if n.startswith(("gen_ai","gateway"))]'
for metric in gateway_requests_total gateway_fallbacks_total gateway_cost_usd_total \
              gen_ai_client_token_usage_bucket gen_ai_client_operation_duration_seconds_bucket; do
  query "$metric" | grep -q '"result":\[{' || fail "no data for $metric"
done
query 'sum(gen_ai_client_operation_duration_seconds_count{error_type="500"})' | grep -q '"value"' || fail "no failed-call series"
echo "   all dashboard metrics present"

echo "== Traces in Jaeger (API v3, OTLP JSON)"
start=$(python3 -c 'import datetime as d; print((d.datetime.now(d.timezone.utc)-d.timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ"))')
end=$(python3 -c 'import datetime as d; print((d.datetime.now(d.timezone.utc)+d.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"))')
url="$JAEGER/api/v3/traces?query.service_name=llm-gateway-otel&query.start_time_min=$start&query.start_time_max=$end&query.search_depth=50"
for _ in $(seq 1 30); do
  traces=$(curl -fs "$url" || true)
  echo "$traces" | grep -q 'gen_ai.provider.name' && break; sleep 2
done
echo "$traces" | python3 -c '
import json, sys
spans = [s for rs in json.load(sys.stdin)["result"]["resourceSpans"] for ss in rs["scopeSpans"] for s in ss["spans"]]
names = {s["name"] for s in spans}
def value(v): return next(iter(v.values()))
tags = {(a["key"], str(value(a["value"]))) for s in spans for a in s.get("attributes", [])}
assert {"gateway triage", "chat fail-500", "chat ok-local", "chat ok-hosted"} <= names, names
assert ("gen_ai.operation.name", "chat") in tags and ("gateway.fallback", "True") in tags, sorted(tags)[:30]
assert ("error.type", "500") in tags and ("gen_ai.request.stream", "True") in tags, sorted(tags)[:30]
print(f"   {len(spans)} spans, names: {sorted(names)}")
' || fail "traces are missing"
echo "   Jaeger UI: $JAEGER"

echo "== Grafana dashboard"
curl -fs "$GRAFANA/api/search?query=LLM%20gateway" | grep -q 'llm-gateway-otel' || fail "dashboard not provisioned"
echo "   dashboard provisioned: $GRAFANA/d/llm-gateway-otel"
echo "== Budgets survive a new container"
spend() { curl -fs "$GW/v1/usage" -H "$AUTH" | python3 -c 'import json,sys; print(json.load(sys.stdin)["spent_today_usd"])'; }
before=$(spend)
docker compose up -d --force-recreate --no-deps --wait gateway >/dev/null 2>&1
after=$(spend)
[ "$before" = "$after" ] && [ "$after" != "0.0" ] && [ "$after" != "0" ] || fail "spend was $before before and $after after"
echo "   spent today: $after USD, before and after"
echo "Smoke test passed."
