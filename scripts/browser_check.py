"""Run from the repository root with python -m scripts.browser_check."""
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time

from fastapi.staticfiles import StaticFiles
import uvicorn

import src.api.app as api
from src.inference.bundle import BUNDLE_PATH


def main():
    root = api.ROOT
    with tempfile.TemporaryDirectory() as temp, socket.socket() as sock:
        # Never point the deletion check at the developer's running server or database.
        api.ROOT = Path(temp)
        shutil.copytree(root / BUNDLE_PATH, api.ROOT / BUNDLE_PATH)
        token = secrets.token_hex(16)

        @api.app.get('/_browser_check')
        def isolated_server():
            return {'token': token}

        api.app.mount('/', StaticFiles(directory=root / 'frontend/dist', html=True))
        sock.bind(('127.0.0.1', 0))
        server = uvicorn.Server(uvicorn.Config(api.app, log_level='warning'))
        thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError('Isolated API did not start')
                time.sleep(.05)
            subprocess.run(['node', 'frontend/e2e/workflow.mjs'], cwd=root, check=True,
                           input=f'{sock.getsockname()[1]} {token}', text=True, timeout=120)
        finally:
            server.should_exit = True
            thread.join(timeout=5)


if __name__ == '__main__':
    main()
