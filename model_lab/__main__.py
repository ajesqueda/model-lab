"""Start the app on your machine and open it in the browser.

    python -m model_lab                 http://127.0.0.1:8000
    python -m model_lab --port 8050 --no-browser
"""

from __future__ import annotations

import argparse
import threading
import webbrowser


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="model_lab", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1",
                        help="127.0.0.1 keeps it on this machine (the default)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    import uvicorn

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    print(f"model-lab running at {url}  (Ctrl-C to stop)")
    uvicorn.run("model_lab.app:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
