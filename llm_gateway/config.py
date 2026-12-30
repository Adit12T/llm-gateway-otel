"""Gateway configuration (YAML). It holds no secret: provider keys come from environment variables
and client keys are stored as SHA-256 hashes."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import yaml


class ConfigError(ValueError):
    """The configuration is not valid."""


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str               # OpenAI-compatible base URL, e.g. http://localhost:11434/v1
    provider_name: str          # value for gen_ai.provider.name, e.g. "openai", "ollama"
    api_key_env: str | None = None
    type: str = "openai"        # "openai" (any OpenAI-compatible server) or "bedrock" (Converse API)

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None

    @property
    def server(self) -> tuple[str, int]:
        url = urlparse(self.base_url)
        return url.hostname or "", url.port or (443 if url.scheme == "https" else 80)


@dataclass(frozen=True)
class Target:
    provider: str
    model: str
    input_per_mtok: float = 0.0     # USD per million input tokens
    output_per_mtok: float = 0.0    # USD per million output tokens

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


@dataclass(frozen=True)
class Route:
    alias: str
    targets: tuple[Target, ...]
    timeout_s: float = 60.0


@dataclass(frozen=True)
class Client:
    name: str
    key_sha256: str
    daily_budget_usd: float | None = None   # None: no limit


@dataclass
class Config:
    providers: dict[str, Provider]
    routes: dict[str, Route]
    clients: list[Client]
    capture_content: bool = False
    service_name: str = "llm-gateway-otel"
    budget_db: str | None = None            # None: spend is in memory and a restart resets it
    extra: dict = field(default_factory=dict)

    def client_for_key(self, key: str) -> Client | None:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        found = None
        for client in self.clients:
            if hmac.compare_digest(client.key_sha256, digest):
                found = client
        return found


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(text: str) -> str:
    """Replace ${NAME} and ${NAME:-default} with environment values (for URLs, not secrets)."""
    def value(match: re.Match[str]) -> str:
        found = os.environ.get(match.group(1))
        if found:
            return found
        if match.group(2) is not None:
            return match.group(2)
        raise ConfigError(f"environment variable {match.group(1)} is not set")
    return _ENV.sub(value, text)


def load_config(path: str | Path) -> Config:
    try:
        raw = yaml.safe_load(expand_env(Path(path).read_text(encoding="utf-8"))) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    return parse_config(raw)


def parse_config(raw: dict) -> Config:
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")

    providers: dict[str, Provider] = {}
    for name, spec in (raw.get("providers") or {}).items():
        spec = spec or {}
        if not spec.get("base_url"):
            raise ConfigError(f"providers.{name}.base_url is required")
        kind = str(spec.get("type", "openai"))
        if kind not in ("openai", "bedrock"):
            raise ConfigError(f"providers.{name}.type must be openai or bedrock")
        default_name = "aws.bedrock" if kind == "bedrock" else name     # the GenAI conventions' name for Bedrock
        providers[name] = Provider(name=name, base_url=str(spec["base_url"]).rstrip("/"),
                                   provider_name=str(spec.get("provider_name", default_name)),
                                   api_key_env=spec.get("api_key_env"), type=kind)
    if not providers:
        raise ConfigError("at least one provider is required")

    routes: dict[str, Route] = {}
    for alias, spec in (raw.get("models") or {}).items():
        spec = spec or {}
        targets = []
        for t in spec.get("targets") or ():
            if t.get("provider") not in providers:
                raise ConfigError(f"models.{alias}: unknown provider {t.get('provider')!r}")
            if not t.get("model"):
                raise ConfigError(f"models.{alias}: every target needs a model")
            price = t.get("price") or {}
            targets.append(Target(provider=t["provider"], model=str(t["model"]),
                                  input_per_mtok=float(price.get("input_per_mtok", 0)),
                                  output_per_mtok=float(price.get("output_per_mtok", 0))))
        if not targets:
            raise ConfigError(f"models.{alias}: at least one target is required")
        routes[alias] = Route(alias=alias, targets=tuple(targets), timeout_s=float(spec.get("timeout_s", 60)))
    if not routes:
        raise ConfigError("at least one model alias is required")

    clients: list[Client] = []
    for spec in raw.get("clients") or ():
        key_hash = str(spec.get("key_sha256", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", key_hash):
            raise ConfigError(f"client {spec.get('name')!r}: key_sha256 must be 64 hex characters")
        budget = spec.get("daily_budget_usd")
        clients.append(Client(name=str(spec["name"]), key_sha256=key_hash,
                              daily_budget_usd=None if budget is None else float(budget)))
    if not clients:
        raise ConfigError("at least one client is required")

    return Config(providers=providers, routes=routes, clients=clients,
                  capture_content=bool(raw.get("capture_content", False)),
                  service_name=str(raw.get("service_name", "llm-gateway-otel")),
                  budget_db=str(raw["budget_db"]) if raw.get("budget_db") else None)
