# Generated with OpenAI Codex; see ATTRIBUTION.md.
import argparse
import logging
import os

import uvicorn

from .app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the checkpoint-backed poker API on one CPU worker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    # The usual access log contains capability-bearing session URLs.
    uvicorn.run(create_app(), host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
