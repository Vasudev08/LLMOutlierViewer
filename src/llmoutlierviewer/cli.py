"""Command line entry point: `uv run oee <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config
from .contract import VIS_DATA_DIR


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="oee", description="Outlier Emergence Explorer pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("mock", help="generate a synthetic dataset for frontend work")
    s.add_argument("--out", type=Path, default=VIS_DATA_DIR / "mock")
    s.add_argument("--layers", type=int, default=24)
    s.add_argument("--d-model", type=int, default=1024)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("validate", help="check a dataset directory against the contract")
    s.add_argument("dir", type=Path, nargs="?", default=VIS_DATA_DIR / "mock")

    s = sub.add_parser("serve", help="serve the visualization at http://localhost:PORT")
    s.add_argument("--port", type=int, default=8000)

    model_arg = {"default": config.DEFAULT_MODEL, "choices": sorted(config.MODELS)}

    s = sub.add_parser("probe", help="[Track 1] build the probe set")
    s.add_argument("--model", **model_arg)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("pilot", help="[Track 2] week-1 go/no-go pilot")
    s.add_argument("--model", **model_arg)
    s.add_argument("--steps", type=int, nargs="+", default=list(config.PILOT_STEPS))
    s.add_argument("--batch-size", type=int, default=8)

    s = sub.add_parser("run", help="[Track 2] full extraction over all checkpoints")
    s.add_argument("--model", **model_arg)
    s.add_argument("--steps", type=int, nargs="+", default=list(config.STEPS))
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--keep-checkpoints", action="store_true")
    s.add_argument("--only", choices=["stats", "quant"], help="produce only one track's data")

    a = p.parse_args(argv)

    if a.cmd == "mock":
        from .mock import generate
        from .validate import validate

        out = generate(a.out, n_layers=a.layers, d_model=a.d_model, seed=a.seed)
        problems = validate(out)
        print(f"wrote {out}" + ("" if not problems else f" with {len(problems)} problems"))
        for msg in problems:
            print("  -", msg)
        sys.exit(1 if problems else 0)

    elif a.cmd == "validate":
        from .validate import validate

        problems = validate(a.dir)
        for msg in problems:
            print("  -", msg)
        print("OK" if not problems else f"{len(problems)} problems")
        sys.exit(1 if problems else 0)

    elif a.cmd == "serve":
        import functools
        import http.server

        class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
            # Without this, browsers cache the JS modules heuristically and keep running
            # old code after an edit. no-cache still allows cheap 304 revalidation.
            def end_headers(self):
                self.send_header("Cache-Control", "no-cache")
                super().end_headers()

        root = VIS_DATA_DIR.parent
        handler = functools.partial(NoCacheHandler, directory=root)
        print(f"Serving {root} at http://localhost:{a.port}/  (?data=<dataset> to switch)")
        http.server.ThreadingHTTPServer(("", a.port), handler).serve_forever()

    elif a.cmd == "probe":
        from .probe import build_probe_set
        from .probe_io import PROBE_PATH, save_probe

        save_probe(build_probe_set(a.model, a.seed))
        print(f"wrote {PROBE_PATH}")

    elif a.cmd == "pilot":
        from .pilot import run_pilot

        run_pilot(a.model, tuple(a.steps), a.batch_size)

    elif a.cmd == "run":
        from .run import run_all

        run_all(a.model, tuple(a.steps), a.batch_size, a.keep_checkpoints, a.only)


if __name__ == "__main__":
    main()
