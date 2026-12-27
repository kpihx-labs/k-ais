"""Command-line interface for k-ais."""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from k_ais.capabilities import scan_capabilities
from k_ais.discovery import OptionsCache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="k-ais", description="Local AI microservice")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the HTTP server")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=11440, help="Bind port (default: 11440)")

    caps = subparsers.add_parser("capabilities", help="Print the live backend capability map")
    caps.add_argument("--refresh", action="store_true", help="Explicitly re-probe all backends")

    args = parser.parse_args(argv)
    if args.command == "serve":
        uvicorn.run("k_ais.server:app", host=args.host, port=args.port)
        return 0
    if args.command == "capabilities":
        snapshot = scan_capabilities()
        schema = OptionsCache().get(refresh=args.refresh, snapshot=snapshot)
        print(json.dumps({**snapshot, "schema": schema, "options": schema}, indent=2))
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
