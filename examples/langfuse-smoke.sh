#!/usr/bin/env bash
# Sends Bedrock-format calls (to the mock in tests/fake_bedrock.py) through the gateway to a running Langfuse, then
# reads them back from the Langfuse API. It checks both authentication modes. Needs LANGFUSE_HOST,
# LANGFUSE_PROJECT_ID, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LANGFUSE_HOST:?}" "${LANGFUSE_PROJECT_ID:?}" "${LANGFUSE_PUBLIC_KEY:?}" "${LANGFUSE_SECRET_KEY:?}"
PROJECT_ID=$LANGFUSE_PROJECT_ID
export BEDROCK_URL=http://127.0.0.1:9200 BEDROCK_MODEL_ID AWS_BEARER_TOKEN_BEDROCK=mock-key
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
python -m tests.fake_bedrock & sleep 2

run() {   # $1: model ID, used to find this run in Langfuse
  BEDROCK_MODEL_ID=$1 python -m llm_gateway --config examples/config.bedrock.yaml serve --port 8101 & local pid=$!
  for _ in $(seq 1 30); do curl -fs -o /dev/null http://127.0.0.1:8101/healthz && break; sleep 1; done
  for stream in false true; do
    curl -fsS -o /dev/null http://127.0.0.1:8101/v1/chat/completions -H 'authorization: Bearer demo-key' \
      -H 'content-type: application/json' \
      -d "{\"model\":\"assistant\",\"stream\":$stream,\"messages\":[{\"role\":\"user\",\"content\":\"secret-prompt-text\"}]}"
  done
  sleep 6                       # the batch exporter sends every 5 seconds
  kill -INT "$pid"; wait "$pid" 2>/dev/null || true
  python - "$1" <<'PY'
import base64, datetime as d, json, os, sys, time, urllib.parse, urllib.request

model, now = sys.argv[1], d.datetime.now(d.timezone.utc)
query = urllib.parse.urlencode({
    "fromStartTime": (now - d.timedelta(minutes=10)).isoformat(), "toStartTime": (now + d.timedelta(minutes=10)).isoformat(),
    "name": f"chat {model}", "fields": "core,basic,io,model,usage,metadata,trace_context"})
key = f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()
request = urllib.request.Request(f"{os.environ['LANGFUSE_HOST']}/api/public/v2/observations?{query}",
                                 headers={"Authorization": "Basic " + base64.b64encode(key).decode()})
rows = []
for _ in range(40):
    try:
        rows = json.load(urllib.request.urlopen(request, timeout=10))["data"]
    except urllib.error.HTTPError as exc:
        print("   ", exc.code, exc.read()[:300])
    if len(rows) >= 2:
        break
    time.sleep(3)
assert len(rows) == 2, rows
for row in rows:
    print("   ", {k: row.get(k) for k in ("name", "type", "model", "userId", "traceName", "usageDetails", "totalCost")})
    assert row["type"] == "GENERATION" and row["userId"] == "exception-desk"
    assert row["traceName"] == "gateway assistant"
    assert abs(float(row["totalCost"]) - (12 * 1.0 + 5 * 5.0) / 1e6) < 1e-9, row["totalCost"]
    assert row["usageDetails"]["output"] == 5, row["usageDetails"]
    assert "secret-prompt-text" not in json.dumps(row)      # content capture is off
PY
}

echo "== Bearer authentication (project ID)"
run "demo-bearer"
echo "== Basic authentication (public key)"
unset LANGFUSE_PROJECT_ID
run "demo-basic"
echo "Langfuse smoke test passed (project $PROJECT_ID)."
