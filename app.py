#!/usr/bin/env python3
"""Entrypoint. Serves the lean helper app by default; LEGACY_HARNESS=1 serves the old workspace harness."""

import os
import sys

if os.getenv("LEGACY_HARNESS", "0").strip().lower() in {"1", "true", "yes", "on"}:
    from src.python import harness as _module
    _app = _module.app
else:
    from src.python.helper import server as _module
    _app = _module.app


def _bound_sockets(hosts, port):
    """One listening socket per address, so the app can be reachable on exactly those (e.g. localhost + tailnet)."""
    import socket

    socks = []
    for host in hosts:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(2048)
        sock.set_inheritable(True)
        socks.append(sock)
    return socks


if __name__ == "__main__":
    import uvicorn

    kwargs = _module.build_uvicorn_run_kwargs()
    # APP_HOSTS=127.0.0.1,100.x.y.z binds only those addresses (APP_HOST binds one, default all interfaces)
    hosts = [h.strip() for h in os.getenv("APP_HOSTS", "").split(",") if h.strip()]
    if hosts:
        sockets = _bound_sockets(hosts, kwargs.pop("port"))
        kwargs.pop("host", None)
        uvicorn.Server(uvicorn.Config(_app, **kwargs)).run(sockets=sockets)
    else:
        uvicorn.run(_app, **kwargs)
else:
    sys.modules[__name__] = _module
