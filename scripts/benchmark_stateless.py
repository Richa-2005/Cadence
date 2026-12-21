"""Synthetic D1 benchmark. Runs only on loopback, no external URLs or human data."""
from concurrent.futures import ThreadPoolExecutor
import json
import socket
import threading
import time

import httpx
import numpy as np
import torch
import uvicorn

from src.inference.bundle import VERSION, load_bundle
from src.public_api.app import DEFAULT_BUNDLE, compare, create_app
from src.public_api.schema import decode_samples


def fixture(rng, length):
    holds = rng.integers(38_000, 137_000, length)
    dd = rng.integers(64_000, 215_000, length - 1)
    return np.stack([holds, np.r_[0, dd - holds[:-1]], np.r_[0, dd]], axis=1).tolist()


def measure(label, operation, runs=60):
    for _ in range(5):
        operation()
    elapsed = []
    for _ in range(runs):
        start = time.perf_counter()
        operation()
        elapsed.append((time.perf_counter() - start) * 1000)
    print(label, 'p50/p95 ms', np.round(np.percentile(elapsed, [50, 95]), 3))


def memory(stage):
    try:
        import psutil
    except ImportError:
        print('Optional psutil absent, skipping RSS')
        return
    print(stage, 'RSS MiB', round(psutil.Process().memory_info().rss / 2**20, 2))


def run(client, bundle):
    rng = np.random.default_rng(123)
    headers = {'Content-Type': 'application/json'}
    ready = client.get('/readyz')
    assert ready.json() == dict(version=VERSION, ready=True)
    memory('ready')
    for length in (19, 70):
        samples = [fixture(rng, length) for _ in range(7)]
        for count in (1, 2):
            data = dict(version=VERSION, enrollment=samples[:5], probes=samples[5:5+count])
            body = json.dumps(data, separators=(',', ':')).encode()
            x, mask = decode_samples(data)
            expected = compare(bundle, x, mask)

            def request():
                r = client.post('/v1/verify', content=body, headers=headers)
                if r.status_code != 200 or r.json() != expected:
                    raise RuntimeError('HTTP comparison mismatch')

            print(length, 'events', count, 'probe(s)', len(body), 'bytes')
            if count == 1:
                measure('embed one', lambda: bundle.service.embed(x[:1], mask[:1]))
                measure('enrol five', lambda: bundle.service.enrol(x[:5], mask[:5]))
            measure('compare', lambda: compare(bundle, x, mask))
            measure('HTTP', request)
            memory('after HTTP')
        # All futures complete before changing the paired fixture.
        with ThreadPoolExecutor(4) as pool:
            def burst():
                futures = [pool.submit(request) for _ in range(4)]
                for future in futures:
                    future.result()
            measure('four paired requests, whole burst', burst, runs=20)
        memory('after bursts')
    bad = client.post('/v1/verify', json={'probes': 'synthetic-private-734581'})
    assert bad.status_code == 422 and bad.json() == {'error': 'invalid_samples'}


def main():
    print('CPU threads', torch.get_num_threads())
    start = time.perf_counter()
    load_bundle(DEFAULT_BUNDLE)
    print('first bundle load ms', round(1000 * (time.perf_counter() - start), 3))
    measure('warm bundle load', lambda: load_bundle(DEFAULT_BUNDLE), runs=10)
    app = create_app()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level='warning'))
        thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError('D1 startup failed')
                time.sleep(.01)
            with httpx.Client(base_url=f'http://127.0.0.1:{sock.getsockname()[1]}',
                              trust_env=False, timeout=10) as client:
                run(client, app.state.bundle)
        finally:
            server.should_exit = True
            thread.join(timeout=5)


if __name__ == '__main__':
    main()
