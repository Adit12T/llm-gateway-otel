"""Command line: serve, hash-key, check."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import sys

from .config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-gateway", description="OpenAI-compatible LLM gateway with OpenTelemetry")
    parser.add_argument("--config", default="config.yaml", help="config file (default: config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the gateway")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8100)
    sub.add_parser("check", help="validate the config and list the model aliases")
    sub.add_parser("hash-key", help="print the SHA-256 of a client key (input hidden)")
    args = parser.parse_args(argv)

    if args.command == "hash-key":
        print(hashlib.sha256(getpass.getpass("Client key (input hidden): ").encode("utf-8")).hexdigest())
        return 0
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.command == "check":
        for alias, route in config.routes.items():
            chain = " -> ".join(f"{t.provider}/{t.model}" for t in route.targets)
            print(f"  {alias:16} {chain}")
        for name, provider in config.providers.items():
            if provider.api_key_env and not provider.api_key:
                print(f"  warning: {provider.api_key_env} is not set (provider {name})")
        if config.budget_db is None and any(c.daily_budget_usd is not None for c in config.clients):
            print("  warning: budget_db is not set, so a restart resets the daily budgets")
        return 0

    import uvicorn

    from .app import create_app
    from .telemetry import setup_from_env

    uvicorn.run(create_app(config, tel=setup_from_env(config.service_name)), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
