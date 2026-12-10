"""An OpenAI-compatible chat server for tests and the Docker demo. The model name picks the behaviour:

ok-*        normal answer          fail-500 / fail-429   that HTTP status
bad-400     a 400 the gateway must not retry            slow   answers after 2 seconds
"""

from __future__ import annotations

import asyncio
import json

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

USAGE = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17,
         "prompt_tokens_details": {"cached_tokens": 4}}


class FakeLLM:
    def __init__(self):
        self.requests: list[dict] = []
        self.headers: list[dict] = []

    def app(self) -> Starlette:
        async def chat(request: Request) -> Response:
            body = await request.json()
            self.requests.append(body)
            self.headers.append(dict(request.headers))
            model = body["model"]
            if model == "slow":
                await asyncio.sleep(2)
            if model.startswith("fail-"):
                return JSONResponse({"error": {"message": "upstream failure"}}, status_code=int(model[5:]))
            if model == "bad-400":
                return JSONResponse({"error": {"message": "bad request", "type": "invalid_request_error"}}, status_code=400)
            if body.get("stream"):
                return StreamingResponse(self._stream(model, body), media_type="text/event-stream")
            return JSONResponse({"id": "chatcmpl-1", "object": "chat.completion", "model": f"{model}-2026",
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": "Hello world"}}],
                                 "usage": USAGE})

        async def models(_: Request) -> Response:
            return JSONResponse({"object": "list", "data": []})

        return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"]), Route("/v1/models", models)])

    async def _stream(self, model: str, body: dict):
        base = {"id": "chatcmpl-2", "object": "chat.completion.chunk", "model": f"{model}-2026"}
        chunks = [
            {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        if (body.get("stream_options") or {}).get("include_usage"):
            chunks.append({**base, "choices": [], "usage": USAGE})
        for chunk in chunks:
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"


if __name__ == "__main__":
    import os

    import uvicorn

    uvicorn.run(FakeLLM().app(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "9100")))
