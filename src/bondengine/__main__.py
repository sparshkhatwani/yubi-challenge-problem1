"""Command line: `python -m bondengine [demo|price|curve|demand|batch|serve]`."""

import argparse
import json
import sys

from bondengine import __version__, service
from bondengine.demo import run_demo
from bondengine.server import create_server

_REQUESTS = {
    "price": service.price,
    "curve": service.curve,
    "demand": service.demand,
    "batch": service.batch,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bondengine", description="Bond pricing engine")
    parser.add_argument("--version", action="version", version=f"bondengine {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("demo", help="run every feature on the sample data (default)")
    for name in _REQUESTS:
        command = commands.add_parser(name, help=f"{name} from a JSON request")
        command.add_argument("file", help="JSON request file, or - for standard input")
    serve = commands.add_parser("serve", help="start the web UI and JSON API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command in (None, "demo"):
        run_demo()
        return 0
    if args.command == "serve":
        with create_server(args.host, args.port) as server:
            print(f"bondengine listening on port {server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return 0

    try:
        if args.file == "-":
            request = json.load(sys.stdin)
        else:
            with open(args.file, encoding="utf-8-sig") as handle:
                request = json.load(handle)
        result = _REQUESTS[args.command](request)
    except KeyError as error:
        print(f"error: missing field {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, ArithmeticError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
