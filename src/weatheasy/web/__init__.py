from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings
from .repository import StorageReadTimeoutError
from .routes import cfs2_router, cmip6_router, common_router, era5_router
from .state import AppState, create_state
from weatheasy import __version__
from weatheasy.error import BaseValueError, CFS2Error
from weatheasy.storage import StorageError


async def handle_value_error(_request: Request, err: BaseValueError) -> JSONResponse:
    return JSONResponse({'detail': str(err)}, 422)


async def handle_storage_timeout(_request: Request, _err: StorageReadTimeoutError) -> JSONResponse:
    return JSONResponse({'detail': 'Storage read timed out'}, 504)


async def handle_unavailable_data(
    _request: Request, _err: StorageError | CFS2Error
) -> JSONResponse:
    return JSONResponse({'detail': 'Weather data unavailable'}, 503)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an API for the configured sources without opening their stores."""
    settings = settings if settings is not None else Settings()
    sources = settings.sources

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[AppState]:
        # All sources share a budget separate from response streaming.
        limiter = CapacityLimiter(40)
        # Discovery reads only metadata and stays available during long point queries.
        discovery_limiter = CapacityLimiter(4)
        yield await to_thread.run_sync(
            create_state, settings, limiter, discovery_limiter, limiter=limiter
        )

    app = FastAPI(
        title='WeathEasy',
        root_path=settings.root_path,
        version=__version__ or 'unknown',
        exception_handlers={
            BaseValueError: handle_value_error,
            StorageReadTimeoutError: handle_storage_timeout,
            StorageError: handle_unavailable_data,
            CFS2Error: handle_unavailable_data,
        },
        lifespan=lifespan,
    )
    if settings.enable_cors:
        app.add_middleware(CORSMiddleware, allow_methods='*', allow_origin_regex='.*')

    app.include_router(common_router)
    if sources.cfs2:
        app.include_router(cfs2_router)
    if sources.cmip6:
        app.include_router(cmip6_router)
    if sources.era5:
        app.include_router(era5_router)

    return app
