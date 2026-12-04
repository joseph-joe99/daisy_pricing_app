"""python -m daisy  ->  serve the demo dataset.

It is served on this computer's network IP address only, so other computers on the network can open it at that
address. python -m daisy --host 127.0.0.1 keeps it to this computer only; --host 0.0.0.0 serves every address.
"""
import argparse
import socket
import threading
import webbrowser

from shiny import run_app
from .app import demo_app


def network_address() -> str:
    """This computer's address on the local network (what other computers type in their browser)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))  # no data is sent: it only picks the outgoing network interface
            return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def serve(
    app,
    host: str | None = None,
    port: int = 8000,
    launch_browser: bool = True,
    ssl_certfile: str | None = None,
    ssl_keyfile: str | None = None,
) -> None:
    """Run a Daisy app on this computer's network IP address only (when ``host`` is None).

    Pass ``host="127.0.0.1"`` to keep the app to this computer, or ``host="0.0.0.0"`` to serve every address of
    this computer (then localhost works too). Pass ``ssl_certfile`` and ``ssl_keyfile`` to serve HTTPS on the same
    single port instead of HTTP.
    """
    if bool(ssl_certfile) != bool(ssl_keyfile):
        raise ValueError("HTTPS needs both a certificate file and a key file")
    scheme = "https" if ssl_certfile else "http"
    host = host or network_address()
    everywhere = host in ("0.0.0.0", "::")
    address = network_address() if everywhere else host
    print(f"Daisy is running at {scheme}://{address}:{port}", flush=True)
    if everywhere:
        print(f"On this computer you can also use {scheme}://localhost:{port}", flush=True)
    if launch_browser:  # opened here because a browser cannot open the listening address 0.0.0.0 on every system
        threading.Timer(1.5, webbrowser.open, args=(f"{scheme}://{address}:{port}",)).start()
    extra = {"ssl_certfile": ssl_certfile, "ssl_keyfile": ssl_keyfile} if ssl_certfile else {}
    try:
        run_app(app, host=host, port=port, launch_browser=False, **extra)
    finally:
        # Ctrl+C or any shutdown: stop any tuning still running and save its best settings before exiting
        from .tuning import stop_all_runs

        stopped = stop_all_runs()
        if stopped:
            print(f"Stopped {stopped} tuning run(s); their best settings were saved to the tuning_results folder.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m daisy", description="Serve the Daisy demo dataset.")
    parser.add_argument(
        "--host",
        default=None,
        help="address to listen on (default: this computer's network IP address only; 127.0.0.1 for this "
        "computer only; 0.0.0.0 for every address, which also makes localhost work)",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--cert",
        dest="ssl_certfile",
        default=None,
        help="TLS certificate file: with --key, serves HTTPS on the same port",
    )
    parser.add_argument("--key", dest="ssl_keyfile", default=None, help="TLS private key file for --cert")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser on this computer")
    args = parser.parse_args()
    serve(demo_app(), args.host, args.port, not args.no_browser, args.ssl_certfile, args.ssl_keyfile)
