"""Local-only D1 entry point. No local research router, session or database."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from src.inference.bundle import BUNDLE_PATH, ServingBundle, load_bundle
from src.public_api.schema import (
    ENROLLMENT_COUNT, MAX_BYTES, VersionMismatch, decode_samples, parse_body,
)

DEFAULT_BUNDLE = Path(__file__).resolve().parents[2] / BUNDLE_PATH


def response(data, status=200):
    return JSONResponse(data, status_code=status, headers={'Cache-Control': 'no-store'})


def error(status, code):
    return response({'error': code}, status)


def compare(bundle: ServingBundle, features, mask):
    """One short-lived reference per request. Never return the service diagnostics."""
    n = ENROLLMENT_COUNT
    count = len(features) - n
    reference = bundle.service.enrol(features[:n], mask[:n])
    result = bundle.service.verify(features[n:], mask[n:], reference, attempts=count,
                                   threshold=bundle.policies[count]['threshold'])
    if type(result['accepted']) is not bool:
        raise RuntimeError('No decision')
    return {'version': bundle.version, 'attempts': count, 'accepted': result['accepted']}


def create_app(directory: Path = DEFAULT_BUNDLE):
    @asynccontextmanager
    async def lifespan(application):
        application.state.bundle = load_bundle(directory)
        try:
            yield
        finally:
            application.state.bundle = None

    api = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None,
                  redirect_slashes=False)
    api.state.bundle = None

    @api.exception_handler(HTTPException)
    async def route_error(request, exc):
        return error(exc.status_code, 'not_found' if exc.status_code == 404 else 'method_not_allowed')

    @api.get('/healthz')
    async def health():
        return response({'ok': True})

    @api.get('/readyz')
    async def ready():
        bundle = api.state.bundle
        if bundle is None:
            return error(503, 'not_ready')
        return response({'ready': True, 'version': bundle.version})

    @api.post('/v1/verify')
    async def verify(request: Request):
        bundle = api.state.bundle
        if bundle is None:
            return error(503, 'not_ready')
        if request.scope['query_string']:
            return error(400, 'invalid_request')
        if (request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json'
                or 'content-encoding' in request.headers):
            return error(415, 'unsupported_media_type')

        # Never bind the request body to FastAPI's default reflective validation handler.
        try:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BYTES:
                    return error(413, 'too_large')
                body.extend(chunk)
            payload = parse_body(body)
        except (ValueError, RecursionError):
            return error(400, 'invalid_request')
        try:
            features, mask = decode_samples(payload)
        except VersionMismatch:
            return error(409, 'version_mismatch')
        except ValueError:
            return error(422, 'invalid_samples')
        try:
            return response(await run_in_threadpool(compare, bundle, features, mask))
        except Exception:
            # Do not propagate input-bearing exceptions to ASGI traceback logging.
            return error(500, 'inference_failed')

    return api


app = create_app()
