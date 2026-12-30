"""A Bedrock Runtime Converse server for tests. The model name picks the behaviour, as in fake_llm.py."""

from __future__ import annotations

import json
import struct
import zlib
from urllib.parse import unquote

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

USAGE = {"inputTokens": 8, "outputTokens": 5, "totalTokens": 17, "cacheReadInputTokens": 4, "cacheWriteInputTokens": 0}


def frame(payload: dict, **headers: str) -> bytes:
    raw = b""
    for name, value in headers.items():
        key, text = f":{name.replace('_', '-')}".encode(), value.encode()
        raw += bytes([len(key)]) + key + b"\x07" + struct.pack(">H", len(text)) + text
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 16 + len(raw) + len(body), len(raw))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + raw + body
    return message + struct.pack(">I", zlib.crc32(message))


def event(kind: str, payload: dict) -> bytes:
    return frame(payload, event_type=kind, content_type="application/json", message_type="event")


def text_stream() -> list[bytes]:
    return [event("messageStart", {"role": "assistant"}),
            event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hello"}}),
            event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": " wörld"}}),
            event("contentBlockStop", {"contentBlockIndex": 0}),
            event("messageStop", {"stopReason": "end_turn"}),
            event("metadata", {"usage": USAGE, "metrics": {"latencyMs": 10}})]


def tool_stream() -> list[bytes]:
    use = {"toolUseId": "t-1", "name": "lookup"}
    return [event("messageStart", {"role": "assistant"}),
            event("contentBlockStart", {"contentBlockIndex": 1, "start": {"toolUse": use}}),
            event("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"po":'}}}),
            event("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": ' "7"}'}}}),
            event("contentBlockStop", {"contentBlockIndex": 1}),
            event("messageStop", {"stopReason": "tool_use"}),
            event("metadata", {"usage": USAGE})]


class FakeBedrock:
    def __init__(self):
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.models: list[str] = []

    def app(self) -> Starlette:
        async def call(request: Request) -> Response:
            # The raw path shows how the model ID was escaped
            _, _, model, operation = request.scope["raw_path"].decode().split("/")
            model = unquote(model)
            self.models.append(model)
            self.requests.append(await request.json())
            self.headers.append(dict(request.headers))
            ids = {"x-amzn-requestid": "req-1"}
            if model.startswith("fail-"):
                return JSONResponse({"message": "model error"}, status_code=int(model[5:]), headers=ids)
            if operation == "converse-stream":
                throttled = frame({"message": "slow down"}, exception_type="throttlingException", message_type="exception")
                data = b"".join({"tool": tool_stream, "throttled": lambda: [throttled],
                                 "cut": lambda: text_stream()[:3]}.get(model, text_stream)())
                if model == "damaged":
                    data = data[:40] + bytes([data[40] ^ 1]) + data[41:]

                async def pieces():      # frame borders and network chunks do not line up
                    for at in range(0, len(data), 7):
                        yield data[at:at + 7]
                return StreamingResponse(pieces(), media_type="application/vnd.amazon.eventstream", headers=ids)
            content = [{"text": "Hello wörld"}]
            if model == "tool":
                content = [{"text": "Checking."}, {"toolUse": {"toolUseId": "t-1", "name": "lookup", "input": {"po": "7"}}}]
            return JSONResponse({"output": {"message": {"role": "assistant", "content": content}},
                                 "stopReason": "tool_use" if model == "tool" else "end_turn",
                                 "usage": USAGE, "metrics": {"latencyMs": 10}}, headers=ids)

        return Starlette(routes=[Route("/model/{rest:path}", call, methods=["POST"])])


if __name__ == "__main__":
    import os

    import uvicorn

    uvicorn.run(FakeBedrock().app(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "9200")))
