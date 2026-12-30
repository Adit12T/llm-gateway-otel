"""Amazon Bedrock Converse adapter: OpenAI chat requests in, OpenAI chat responses (JSON or SSE lines) out.

It uses the Bedrock Runtime HTTP API with a Bedrock API key (`Authorization: Bearer ...`), so the gateway
needs no AWS SDK. Streams arrive as `application/vnd.amazon.eventstream` binary frames; `EventStream`
decodes them and checks both CRCs.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import struct
import time
import zlib
from typing import AsyncIterator, Iterator
from urllib.parse import quote

import httpx

FINISH = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls", "max_tokens": "length",
          "model_context_window_exceeded": "length", "guardrail_intervened": "content_filter",
          "content_filtered": "content_filter"}
MAX_FRAME = 24 * 1024 * 1024   # refuse a frame length that no real response has
_DATA_URL = re.compile(r"data:image/(png|jpeg|gif|webp);base64,(.+)", re.DOTALL)


class Unsupported(ValueError):
    """The request uses something this adapter cannot translate, so the gateway tries the next target."""


class StreamError(httpx.HTTPError):
    """An error event, or a damaged frame, inside a stream."""

    def __init__(self, error_type: str, message: str = ""):
        super().__init__(message or error_type)
        self.error_type = error_type


def url(base_url: str, model: str, stream: bool) -> str:
    return f"{base_url}/model/{quote(model, safe='')}/{'converse-stream' if stream else 'converse'}"


# ---- request ---------------------------------------------------------------------------------------------

def _blocks(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content.strip() else []      # Converse refuses blank text blocks
    if not isinstance(content, list):
        raise Unsupported("message content must be text or a list of parts")
    out = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            out += _blocks(str(part.get("text") or ""))
        elif kind == "image_url":
            match = _DATA_URL.fullmatch(str((part.get("image_url") or {}).get("url") or ""))
            if not match:
                raise Unsupported("images must be base64 data URLs (png, jpeg, gif, webp)")
            try:
                base64.b64decode(match.group(2), validate=True)
            except binascii.Error as exc:
                raise Unsupported("image is not valid base64") from exc
            out.append({"image": {"format": match.group(1), "source": {"bytes": match.group(2)}}})
        else:
            raise Unsupported(f"content part {kind!r}")
    return out


def _tool_use(call: dict) -> dict:
    fn = call.get("function") or {}
    try:
        arguments = json.loads(fn.get("arguments") or "{}")
    except (TypeError, json.JSONDecodeError) as exc:
        raise Unsupported("tool call arguments are not JSON") from exc
    return {"toolUse": {"toolUseId": call.get("id"), "name": fn.get("name"), "input": arguments}}


def to_converse(body: dict) -> dict:
    """Translate an OpenAI chat body. `seed`, penalties and other fields that Converse does not have are dropped."""
    if (body.get("n") or 1) != 1:
        raise Unsupported("n > 1")
    if (body.get("response_format") or {}).get("type", "text") != "text":
        raise Unsupported("response_format")       # do not return free text to a caller that asked for JSON

    system: list[dict] = []
    messages: list[dict] = []
    has_tool_blocks = False
    for message in body["messages"]:
        if not isinstance(message, dict):
            raise Unsupported("a message must be an object")
        role = message.get("role")
        if role in ("system", "developer"):
            system += _blocks(message.get("content"))
            continue
        if role == "tool":
            has_tool_blocks = True
            blocks = [{"toolResult": {"toolUseId": message.get("tool_call_id"),
                                      "content": _blocks(message.get("content")) or [{"text": "(empty)"}]}}]
            role = "user"
        elif role in ("user", "assistant"):
            calls = (message.get("tool_calls") or []) if role == "assistant" else []
            has_tool_blocks = has_tool_blocks or bool(calls)
            blocks = _blocks(message.get("content")) + [_tool_use(call) for call in calls]
        else:
            raise Unsupported(f"message role {role!r}")
        if not blocks:
            continue
        if messages and messages[-1]["role"] == role:     # Converse needs alternating roles
            messages[-1]["content"] += blocks
        else:
            messages.append({"role": role, "content": blocks})

    out: dict = {"messages": messages}
    if system:
        out["system"] = system
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
    stop = body.get("stop")
    inference = {"maxTokens": max_tokens, "temperature": body.get("temperature"), "topP": body.get("top_p"),
                 "stopSequences": [stop] if isinstance(stop, str) else stop}
    inference = {key: value for key, value in inference.items() if value is not None}
    if inference:
        out["inferenceConfig"] = inference

    choice = body.get("tool_choice", "auto")
    if choice == "none":
        if has_tool_blocks:
            raise Unsupported("tool_choice none after tool calls")     # Converse needs toolConfig then
    elif body.get("tools"):
        out["toolConfig"] = {"tools": [_tool_spec(tool) for tool in body["tools"]], "toolChoice": _tool_choice(choice)}
    return out


def _tool_spec(tool: dict) -> dict:
    if not isinstance(tool, dict) or tool.get("type") != "function":
        raise Unsupported("only function tools")
    fn = tool.get("function") or {}
    spec = {"name": fn.get("name"), "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}}}
    if fn.get("description"):
        spec["description"] = fn["description"]
    return {"toolSpec": spec}


def _tool_choice(choice) -> dict:
    if choice in ("auto", None):
        return {"auto": {}}
    if choice == "required":
        return {"any": {}}
    if isinstance(choice, dict) and choice.get("type") == "function":
        return {"tool": {"name": (choice.get("function") or {}).get("name")}}
    raise Unsupported(f"tool_choice {choice!r}")


# ---- response --------------------------------------------------------------------------------------------

def usage(raw: dict | None) -> dict:
    """Bedrock's inputTokens leaves out cached tokens; OpenAI's prompt_tokens includes them."""
    raw = raw or {}
    cached = int(raw.get("cacheReadInputTokens") or 0)
    prompt = int(raw.get("inputTokens") or 0) + cached + int(raw.get("cacheWriteInputTokens") or 0)
    completion = int(raw.get("outputTokens") or 0)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached}}


def _finish(reason: str | None) -> str:
    return FINISH.get(reason or "", "stop")


def from_converse(data: dict, model: str, request_id: str | None) -> dict:
    blocks = ((data.get("output") or {}).get("message") or {}).get("content") or []
    message: dict = {"role": "assistant", "content": "".join(b["text"] for b in blocks if "text" in b) or None}
    calls = [{"id": b["toolUse"]["toolUseId"], "type": "function",
              "function": {"name": b["toolUse"]["name"], "arguments": json.dumps(b["toolUse"].get("input") or {})}}
             for b in blocks if "toolUse" in b]
    if calls:
        message["tool_calls"] = calls
    return {"id": request_id or "bedrock", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": _finish(data.get("stopReason"))}],
            "usage": usage(data.get("usage"))}


def error_body(content: bytes) -> bytes:
    """Bedrock's {"message": ...} as an OpenAI error object."""
    try:
        data = json.loads(content)
        message = data.get("message") or data.get("Message")
    except (ValueError, AttributeError):
        message = None
    return json.dumps({"error": {"message": message or "Bedrock refused the request", "type": "invalid_request_error"}}).encode()


# ---- stream ----------------------------------------------------------------------------------------------

class EventStream:
    """Incremental decoder for application/vnd.amazon.eventstream.

    Frame: total length (4) | headers length (4) | CRC of these 8 bytes (4) | headers | payload | CRC of all before (4).
    """

    # value length by header type; types 6 (bytes) and 7 (string) carry a 2-byte length instead
    FIXED = {0: 0, 1: 0, 2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> Iterator[tuple[dict[str, str], bytes]]:
        self.buffer += data
        while len(self.buffer) >= 12:
            total, header_len, crc = struct.unpack_from(">III", self.buffer)
            if zlib.crc32(self.buffer[:8]) != crc or not 16 + header_len <= total <= MAX_FRAME:
                raise StreamError("invalid_event_stream", "bad frame prelude")
            if len(self.buffer) < total:
                return
            frame = bytes(self.buffer[:total])
            del self.buffer[:total]
            if zlib.crc32(frame[:-4]) != struct.unpack(">I", frame[-4:])[0]:
                raise StreamError("invalid_event_stream", "bad frame checksum")
            yield self._headers(frame[12:12 + header_len]), frame[12 + header_len:-4]

    def _headers(self, raw: bytes) -> dict[str, str]:
        headers, at = {}, 0
        try:
            while at < len(raw):
                name_len = raw[at]
                name = raw[at + 1:at + 1 + name_len].decode("utf-8")
                kind = raw[at + 1 + name_len]
                at += 2 + name_len
                if kind in (6, 7):
                    (size,) = struct.unpack_from(">H", raw, at)
                    at += 2
                else:
                    size = self.FIXED[kind]
                if kind == 7:
                    headers[name] = raw[at:at + size].decode("utf-8")
                at += size
        except (IndexError, KeyError, struct.error, UnicodeDecodeError) as exc:
            raise StreamError("invalid_event_stream", "bad frame headers") from exc
        return headers


async def sse_lines(response: httpx.Response, model: str) -> AsyncIterator[str]:
    """The Bedrock event stream as the SSE lines an OpenAI stream has."""
    base = {"id": response.headers.get("x-amzn-requestid") or "bedrock", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model}

    def chunk(delta: dict, finish: str | None = None) -> str:
        return "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    decoder = EventStream()
    tools: dict[int, int] = {}      # contentBlockIndex -> OpenAI tool_calls index
    stopped = False
    async for data in response.aiter_bytes():
        for headers, payload in decoder.feed(data):
            if headers.get(":message-type") in ("exception", "error"):
                raise StreamError(headers.get(":exception-type") or headers.get(":error-code") or "stream_error")
            kind = headers.get(":event-type")
            try:
                event = json.loads(payload or b"{}")
            except ValueError as exc:
                raise StreamError("invalid_event_stream", "payload is not JSON") from exc
            line = None
            if kind == "messageStart":
                line = chunk({"role": "assistant", "content": ""})
            elif kind == "contentBlockStart" and "toolUse" in (event.get("start") or {}):
                use, index = event["start"]["toolUse"], len(tools)
                tools[event["contentBlockIndex"]] = index
                line = chunk({"tool_calls": [{"index": index, "id": use["toolUseId"], "type": "function",
                                              "function": {"name": use["name"], "arguments": ""}}]})
            elif kind == "contentBlockDelta":
                delta = event.get("delta") or {}
                if "text" in delta:
                    line = chunk({"content": delta["text"]})
                elif "toolUse" in delta:
                    line = chunk({"tool_calls": [{"index": tools.get(event["contentBlockIndex"], 0),
                                                  "function": {"arguments": delta["toolUse"].get("input", "")}}]})
            elif kind == "messageStop":
                stopped = True
                line = chunk({}, _finish(event.get("stopReason")))
            elif kind == "metadata":
                line = "data: " + json.dumps({**base, "choices": [], "usage": usage(event.get("usage"))})
            if line:
                yield line
                yield ""
    if not stopped or decoder.buffer:
        raise StreamError("incomplete_stream", "the stream ended early")
    yield "data: [DONE]"
    yield ""
